"""Sensitivity check for the verified-family split: results with and without the families that
were accepted by rule R4 (ambiguous name, accepted because >= 50% of their reports show ransomware
behaviour). Selecting families by behaviour could make the test easier, so the main metrics are
recomputed with those families' ransomware samples removed from the test set. Weights, threshold
(chosen on validation benign) and benign test samples stay the same; no retraining.

Output: experiments/zeroday/ensemble/<split>_r4_sensitivity.csv
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ensemble import standardise  # noqa: E402
from evaluation import run_protocol  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
EXP = ROOT / "experiments" / "zeroday"


def metrics(yv, sv, fv, yt, st, ft, drop, seed):
    keep = ~((yt == 1) & np.isin(ft, list(drop)))
    t = run_protocol({"y": yv, "scores": sv, "family": fv},
                     {"y": yt[keep], "scores": st[keep], "family": ft[keep]}, seed=seed)["test"]
    return t["family_macro_recall"], t["sample_recall"], t["n_families"]


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--split", default="exe_vrw")
    ap.add_argument("--deep", nargs="+", default=["vrw_guide_t64num_k4", "vrw_guide_t64num_k4_in",
                                                  "vrw_guide_t64num_k4_norank", "vrw_guide_t64num_linear"])
    ap.add_argument("--baselines", nargs="+", default=["LinearSVM", "XGBoost", "LogisticRegression"])
    args = ap.parse_args()
    v = pd.read_csv(ROOT / "data_new" / "zeroday" / "verified_families.csv")
    r4 = set(v.loc[v.verified & v.rule.str.startswith("R4"), "family"])
    rows = []
    for seed in (0, 1, 2):
        b = np.load(EXP / "baselines" / f"{args.split}_s{seed}_scores.npz", allow_pickle=True)
        yv, yt, fv, ft = b["y_val"], b["y_test"], b["fam_val"], b["fam_test"]
        scores = {m: (b[f"{m}_val"], b[f"{m}_test"]) for m in args.baselines}
        for run in args.deep:
            d = np.load(EXP / "proto" / f"{run}_s{seed}" / "scores.npz", allow_pickle=True)
            assert (d["y_test"] == yt).all() and (d["fam_test"] == ft).all()
            scores[run] = (d["val"].astype(float), d["test"].astype(float))
        sv_b, st_b = standardise(*scores["LinearSVM"], yv)
        sv_d, st_d = standardise(*scores[args.deep[0]], yv)
        scores[f"{args.deep[0]}+LinearSVM"] = ((sv_b + sv_d) / 2, (st_b + st_d) / 2)
        in_test = sorted(r4 & set(ft[yt == 1]))
        for name, (sv, st) in scores.items():
            full = metrics(yv, sv, fv, yt, st, ft, set(), seed)
            strict = metrics(yv, sv, fv, yt, st, ft, r4, seed)
            rows.append({"model": name, "seed": seed, "r4_families_in_test": len(in_test),
                         "macro_all": full[0], "macro_without_r4": strict[0],
                         "sample_all": full[1], "sample_without_r4": strict[1],
                         "families_all": full[2], "families_without_r4": strict[2]})
    df = pd.DataFrame(rows)
    df.to_csv(EXP / "ensemble" / f"{args.split}_r4_sensitivity.csv", index=False)
    s = df.groupby("model", sort=False)[["macro_all", "macro_without_r4", "r4_families_in_test"]].mean()
    s["difference"] = s.macro_without_r4 - s.macro_all
    print(s.round(3).to_string())


if __name__ == "__main__":
    main()
