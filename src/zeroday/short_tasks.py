"""Guideline "Kısa uygulama görevi": the three short tasks, written to experiments/zeroday/short_tasks/.

1. Episodes from five training families A-E: build two family-out episodes with the same sampler the
   detector uses (proto.sample_episode) and check that support and query families never overlap.
   Also checks, over a full training budget of episodes, that no validation or test family is used.
2. Numerical example: the guideline's process-removal example, recomputed, plus the real counterpart
   from the XAI case studies.
3. Two test families: per-family recall of family-out vs family-in (the research question) and
   vs TF-IDF LinearSVM, with sample counts and telemetry coverage; reports whether the macro-recall
   difference is concentrated in small families.
"""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data import load_split  # noqa: E402
from evaluation import threshold_at_fpr  # noqa: E402
from proto import sample_episode  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
EXP = ROOT / "experiments" / "zeroday"
OUT = EXP / "short_tasks"


def task_episodes(seed, lines, split="exe_allfam"):
    parts, _ = load_split(split, seed, "dataset_t64num")
    tr = parts["train"]
    fam_index = defaultdict(list)
    for i in np.flatnonzero(tr["y"] == 1):
        fam_index[tr["family"][i]].append(i)
    fam_index = {f: np.array(v) for f, v in fam_index.items()}
    benign = np.flatnonzero(tr["y"] == 0)

    # five mid-sized training families play the roles A-E
    sizes = pd.Series({f: len(v) for f, v in fam_index.items()}).sort_values(ascending=False)
    names = list(sizes[(sizes >= 20) & (sizes <= 400)].index[:5])
    letters = dict(zip(names, "ABCDE"))
    small = {f: fam_index[f] for f in names}
    args = SimpleNamespace(mode="family-out", support_families=3, query_families=2, shots=4)
    lines += ["## 1. Two episodes from training families A-E (family-out, seed %d)" % seed, "",
              "| Role | Family | Training samples |", "|---|---|---|"]
    lines += [f"| {letters[f]} | {f} | {len(small[f])} |" for f in names]
    lines.append("")
    rng = np.random.default_rng(seed)
    for e in (1, 2):
        s_idx, q_idx = sample_episode(small, benign, args, rng)
        sf = sorted({letters[f] for f in tr["family"][s_idx][tr["y"][s_idx] == 1]})
        qf = sorted({letters[f] for f in tr["family"][q_idx][tr["y"][q_idx] == 1]})
        overlap = set(sf) & set(qf)
        assert not overlap, overlap
        lines.append(f"- Episode {e}: support families {', '.join(sf)} "
                     f"({int((tr['y'][s_idx] == 1).sum())} ransomware + {int((tr['y'][s_idx] == 0).sum())} benign), "
                     f"query families {', '.join(qf)} ({int((tr['y'][q_idx] == 1).sum())} ransomware + "
                     f"{int((tr['y'][q_idx] == 0).sum())} benign). Overlap: none.")

    # full training budget with the real settings: no overlap, no val/test family
    full = SimpleNamespace(mode="family-out", support_families=24, query_families=8, shots=8)
    held_out = set(parts["val"]["family"][parts["val"]["y"] == 1]) | set(parts["test"]["family"][parts["test"]["y"] == 1])
    rng = np.random.default_rng(seed)
    n, seen = 30 * 60, set()
    for _ in range(n):
        s_idx, q_idx = sample_episode(fam_index, benign, full, rng)
        sf = set(tr["family"][s_idx][tr["y"][s_idx] == 1])
        qf = set(tr["family"][q_idx][tr["y"][q_idx] == 1])
        assert not (sf & qf)
        seen |= sf | qf
    assert not (seen & held_out)
    lines += ["", f"- Check over {n} episodes (30 epochs x 60, real settings: 24 support / 8 query families): "
              f"support-query family overlap 0; validation/test families used 0 of {len(held_out)}; "
              f"{len(seen)} of {len(fam_index)} training families appeared.", ""]


def task_numeric(lines, xai_run="guide_t64num_k4"):
    scale, a, b, thr = 8, 0.80, 0.55, 1.20
    logit = scale * (a - b)
    after = 0.90
    lines += ["## 2. Numerical example (guideline)", "",
              f"- Risk logit = {scale} x ({a:.2f} - {b:.2f}) = {logit:.2f} > threshold {thr:.2f} -> ransomware.",
              f"- Process category removed: logit {after:.2f}; drop = {logit - after:.2f}; {after:.2f} <= {thr:.2f} "
              "-> the decision changes to benign. The model's decision on this report is sensitive to process telemetry.",
              "- Limit: this shows sensitivity, not cause; that process events alone prove ransomware needs expert review "
              "(and in a Transformer removing a category also changes the context of the other categories).", ""]
    case = EXP / "xai" / xai_run / "cases_s0.csv"
    if case.exists():
        c = pd.read_csv(case)
        c = c[c.case == "TP, flips when top category removed"].sort_values("drop", ascending=False).iloc[0]
        lines += [f"- Real counterpart (test set, seed 0, {c.family}): logit {c.base_logit:.2f}; removing "
                  f"{c.category} gives {c.logit_after:.2f} (drop {c['drop']:.2f}), below the threshold -> benign.", ""]


def per_family_recall(y, s, fam, thr):
    pos = y == 1
    return pd.Series(s[pos] > thr).groupby(fam[pos]).mean()


def task_two_families(run_out, run_in, lines, split="exe_allfam"):
    rows = []
    for seed in (0, 1, 2):
        parts, _ = load_split(split, seed, "dataset_t64num")
        cover = pd.Series((parts["test"]["counts"] > 0).sum(1)[parts["test"]["y"] == 1]) \
            .groupby(parts["test"]["family"][parts["test"]["y"] == 1]).mean()
        rec = {}
        for name, run in (("out", run_out), ("in", run_in)):
            d = np.load(EXP / "proto" / f"{run}_s{seed}" / "scores.npz", allow_pickle=True)
            assert (d["sha_test"] == parts["test"]["sha256"]).all()
            thr = threshold_at_fpr(d["val"], d["y_val"], 0.01)
            rec[name] = per_family_recall(d["y_test"], d["test"], d["fam_test"], thr)
        b = np.load(EXP / "baselines" / f"{split}_s{seed}_scores.npz", allow_pickle=True)
        thr = threshold_at_fpr(b["LinearSVM_val"], b["y_val"], 0.01)
        rec["svm"] = per_family_recall(b["y_test"], b["LinearSVM_test"], b["fam_test"], thr)
        n = pd.Series(parts["test"]["family"][parts["test"]["y"] == 1]).value_counts()
        df = pd.DataFrame({"samples": n, "coverage": cover, "recall_out": rec["out"], "recall_in": rec["in"],
                           "recall_svm": rec["svm"]})
        df["seed"] = seed
        rows.append(df.rename_axis("family").reset_index())
    df = pd.concat(rows)
    df.to_csv(OUT / f"per_family_recall_{run_out}.csv", index=False)

    lines += ["## 3. Two test families", ""]
    # where does the family-out vs family-in difference come from? (each family weighs 1/|F_test|)
    lines += ["| Seed | Macro recall out / in | Difference | From families < 10 samples | From families >= 10 samples |",
              "|---|---|---|---|---|"]
    for seed, g in df.groupby("seed"):
        diff = (g.recall_out - g.recall_in) / len(g)
        small = g.samples < 10
        lines.append(f"| {seed} | {g.recall_out.mean():.3f} / {g.recall_in.mean():.3f} | {diff.sum():+.3f} | "
                     f"{diff[small].sum():+.3f} ({int(small.sum())} families) | "
                     f"{diff[~small].sum():+.3f} ({int((~small).sum())} families) |")
    lines.append("")
    g = df[df.seed == 0].sort_values("samples", ascending=False)
    big = g.iloc[0]
    smaller = g[g.samples < 10]
    gap = (smaller.recall_out - smaller.recall_in).abs()
    pick = smaller.loc[gap.idxmax()] if len(smaller) else g.iloc[-1]
    lines += ["Seed 0, the largest test family and the small family with the largest family-out vs family-in gap:", "",
              "| Family | Test samples | Coverage (non-empty categories of 16) | Recall family-out | Recall family-in | Recall LinearSVM |",
              "|---|---|---|---|---|---|"]
    for r in (big, pick):
        lines.append(f"| {r.family} | {int(r.samples)} | {r.coverage:.1f} | {r.recall_out:.3f} | {r.recall_in:.3f} | {r.recall_svm:.3f} |")
    lines += ["", f"Weight in family-macro recall: each of the {len(g)} test families counts 1/{len(g)}; "
              f"{big.family} ({int(big.samples)} samples) and {pick.family} ({int(pick.samples)} samples) weigh the same, "
              f"so a single missed sample of {pick.family} moves macro recall by {1 / pick.samples / len(g):.4f}.", ""]


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run-out", default="guide_t64num_k4")
    ap.add_argument("--run-in", default="guide_t64num_k4_in")
    ap.add_argument("--split", default="exe_allfam")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    lines = [f"# Guideline short tasks (family-out = {args.run_out}, family-in = {args.run_in})", ""]
    task_episodes(0, lines, args.split)
    task_numeric(lines, args.run_out)
    task_two_families(args.run_out, args.run_in, lines, args.split)
    (OUT / f"short_tasks_{args.run_out}.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
