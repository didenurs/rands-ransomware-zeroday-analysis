"""Family-disjoint, sample-balanced train/val/test splits for the zero-day detector.

Ransomware: whole families go to exactly one split. Families are assigned so that each
split gets roughly its target share of *samples* (not of families). A family that would
take up more than --max-family-share of the val or test samples is forced into train,
so that no single family dominates model selection or the final test.
Benign: random split stratified by file extension and year, with the same ratios.

Flags:
  --exe-only                    drop DLL samples from both classes (EXE/DLL shortcut)
  --families all|ransomware-only|verified
                                "ransomware-only" keeps families marked "ransomware" in the draft
                                family_taxonomy.csv; "verified" keeps families marked verified in
                                data_new/zeroday/verified_families.csv (build_verified_families.py)
  --seeds 0 1 2                 one split file per seed

Exact duplicate reports (same token-cache content) are reduced to one sample per label;
content shared by both labels is dropped entirely. This prevents the same report from
appearing in two splits.

Output: data_new/zeroday/splits/<name>_s<seed>.csv  (sha256,label,family,ext,year,row,split)
        data_new/zeroday/splits/<name>_s<seed>.json (summary and checks)
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data_new" / "zeroday"
TAXONOMY = Path(__file__).resolve().parent / "family_taxonomy.csv"
NAMES = ("train", "val", "test")


def filter_pool(meta, exe_only, families):
    pool = meta.copy()
    notes = {"start": len(pool)}
    # Duplicates: drop content shared across labels, then keep one copy per (content, label).
    labels_per_hash = pool.groupby("content_hash")["label"].nunique()
    mixed = labels_per_hash[labels_per_hash > 1].index
    pool = pool[~pool.content_hash.isin(mixed)]
    pool = pool.drop_duplicates(["content_hash", "label"])
    notes["after_dedup"] = len(pool)
    if exe_only:
        pool = pool[pool.ext.str.upper() == "EXE"]
        notes["after_exe_only"] = len(pool)
    if families == "ransomware-only":
        taxonomy = pd.read_csv(TAXONOMY)
        keep = set(taxonomy.loc[taxonomy.category == "ransomware", "family"])
        pool = pool[(pool.label == 0) | pool.family.isin(keep)]
        notes["after_family_filter"] = len(pool)
    elif families == "verified":
        verified = pd.read_csv(OUT / "verified_families.csv")
        keep = set(verified.loc[verified.verified, "family"])
        pool = pool[(pool.label == 0) | pool.family.isin(keep)]
        notes["after_family_filter"] = len(pool)
    return pool.reset_index(drop=True), notes


def assign_families(counts, ratios, max_share, rng, restarts):
    """Greedy, randomised assignment of families to splits.

    Balances both the number of samples and the number of families per split, so train
    keeps a diverse set of families for episodic learning even when a few very large
    families (forced into train) already fill most of its sample quota.
    """
    ratios = np.array(ratios)
    total, n_fam = counts.sum(), len(counts)
    target, target_fam = ratios * total, ratios * n_fam
    forced = [f for f, n in counts.items() if n > max_share * min(target[1], target[2])]
    free = [f for f in counts.index if f not in forced]
    best, best_cost = None, np.inf
    for _ in range(restarts):
        # Fully random order so that seeds differ in which large families are held out;
        # balance comes from choosing the best of many restarts.
        order = list(free)
        rng.shuffle(order)
        load = np.array([counts[forced].sum(), 0.0, 0.0])
        fams = np.array([len(forced), 0.0, 0.0])
        groups = {f: "train" for f in forced}
        for f in order:
            deficit = (target - load) / target + (target_fam - fams) / target_fam
            k = int(np.argmax(deficit))
            groups[f] = NAMES[k]
            load[k] += counts[f]
            fams[k] += 1
        cost = np.abs(load - target).sum() / total + np.abs(fams - target_fam).sum() / n_fam
        if cost < best_cost:
            best, best_cost = groups, cost
    return best, forced, best_cost


def split_benign(benign, ratios, rng):
    split = pd.Series("train", index=benign.index)
    year_bucket = pd.cut(benign.year, [0, 2012, 2016, 2020, 2022, 9999], labels=False)
    for _, idx in benign.groupby([benign.ext.str.upper(), year_bucket]).groups.items():
        idx = np.array(idx)
        rng.shuffle(idx)
        n_val = int(round(ratios[1] * len(idx)))
        n_test = int(round(ratios[2] * len(idx)))
        split[idx[:n_val]] = "val"
        split[idx[n_val:n_val + n_test]] = "test"
    return split


def summarise(df, notes, forced, cost, args, seed):
    out = {"seed": seed, "exe_only": args.exe_only, "families": args.families,
           "ratios": args.ratios, "max_family_share": args.max_family_share,
           "filtering": notes, "forced_to_train": forced, "balance_cost": round(float(cost), 4)}
    for name in NAMES:
        part = df[df.split == name]
        ran = part[part.label == 1]
        fam = ran.family.value_counts()
        out[name] = {
            "ransomware": int(len(ran)), "benign": int((part.label == 0).sum()),
            "families": int(fam.size),
            "families_ge_10_samples": int((fam >= 10).sum()),
            "largest_family": f"{fam.index[0]} ({fam.iloc[0]})" if fam.size else None,
            "largest_family_share": round(float(fam.iloc[0] / len(ran)), 3) if fam.size else None,
            "benign_dll_share": round(float((part[part.label == 0].ext.str.upper() == "DLL").mean()), 3),
            "ransomware_median_year": float(ran.year.median()) if len(ran) else None,
            "benign_median_year": float(part[part.label == 0].year.median()),
        }
    groups = [set(df[(df.split == n) & (df.label == 1)].family) for n in NAMES]
    out["checks"] = {
        "families_disjoint": not any(groups[i] & groups[j] for i in range(3) for j in range(i)),
        "all_splits_have_both_classes": all(df[df.split == n].label.nunique() == 2 for n in NAMES),
        "content_hash_disjoint": int(df.groupby("content_hash").split.nunique().max()) == 1,
    }
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--exe-only", action="store_true")
    parser.add_argument("--families", choices=("all", "ransomware-only", "verified"), default="all")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--ratios", type=float, nargs=3, default=[0.70, 0.15, 0.15])
    parser.add_argument("--max-family-share", type=float, default=0.35,
                        help="max share of val/test samples one family may take")
    parser.add_argument("--restarts", type=int, default=300)
    args = parser.parse_args()

    meta = pd.read_parquet(OUT / "meta.parquet")
    pool, notes = filter_pool(meta, args.exe_only, args.families)
    tag = {"all": "allfam", "ransomware-only": "rw", "verified": "vrw"}[args.families]
    name = f"{'exe' if args.exe_only else 'all'}_{tag}"
    (OUT / "splits").mkdir(parents=True, exist_ok=True)

    for seed in args.seeds:
        rng = np.random.default_rng(seed)
        ran = pool[pool.label == 1]
        counts = ran.family.value_counts()
        groups, forced, cost = assign_families(counts, args.ratios, args.max_family_share,
                                               rng, args.restarts)
        df = pool.copy()
        df["split"] = df.family.map(groups)
        ben = df.label == 0
        df.loc[ben, "split"] = split_benign(df[ben], args.ratios, rng)
        summary = summarise(df, notes, forced, cost, args, seed)
        if not all(summary["checks"].values()):
            raise SystemExit(f"Split checks failed: {summary['checks']}")
        stem = OUT / "splits" / f"{name}_s{seed}"
        df[["sha256", "label", "family", "ext", "year", "row", "split"]].to_csv(f"{stem}.csv", index=False)
        stem.with_suffix(".json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        line = " | ".join(f"{n}: R={summary[n]['ransomware']} B={summary[n]['benign']} "
                          f"fam={summary[n]['families']} top={summary[n]['largest_family']}"
                          for n in NAMES)
        print(f"{name}_s{seed}  forced={forced}  cost={cost:.3f}\n  {line}")


if __name__ == "__main__":
    main()
