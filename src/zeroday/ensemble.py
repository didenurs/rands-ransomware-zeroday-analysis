"""Score-level ensemble of a deep detector and a TF-IDF baseline (no retraining).

Each model's scores are standardised with the mean/std of its *validation benign* scores, so
both live on a "how unusual compared to benign" scale; the ensemble is their equal-weight mean.
Nothing is fitted on the test set: the weight is fixed (0.5) and the 1% FPR threshold is chosen
on validation exactly as for the single models.

Output: experiments/zeroday/ensemble/summary.csv (+ per-run json)
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from evaluation import run_protocol

ROOT = Path(__file__).resolve().parents[2]
EXP = ROOT / "experiments" / "zeroday"


def standardise(val, test, y_val):
    b = val[y_val == 0]
    mu, sd = b.mean(), b.std() + 1e-9
    return (val - mu) / sd, (test - mu) / sd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="exe_allfam")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--deep", nargs="+", default=["tune_linear_e30", "tune_proto_out_e30_k32"])
    ap.add_argument("--baseline", default="LinearSVM")
    args = ap.parse_args()
    out = EXP / "ensemble"
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for seed in args.seeds:
        b = np.load(EXP / "baselines" / f"{args.split}_s{seed}_scores.npz", allow_pickle=True)
        for deep in args.deep:
            d = np.load(EXP / "proto" / f"{deep}_s{seed}" / "scores.npz", allow_pickle=True)
            # rows must refer to the same samples in the same order
            assert (d["y_val"] == b["y_val"]).all() and (d["y_test"] == b["y_test"]).all()
            assert (d["fam_val"] == b["fam_val"]).all() and (d["fam_test"] == b["fam_test"]).all()
            yv, yt = b["y_val"], b["y_test"]
            sv_b, st_b = standardise(b[f"{args.baseline}_val"], b[f"{args.baseline}_test"], yv)
            sv_d, st_d = standardise(d["val"].astype(float), d["test"].astype(float), yv)
            variants = {args.baseline: (sv_b, st_b), deep: (sv_d, st_d),
                        f"{deep}+{args.baseline}": ((sv_b + sv_d) / 2, (st_b + st_d) / 2)}
            for name, (sv, st) in variants.items():
                res = run_protocol({"y": yv, "scores": sv, "family": b["fam_val"]},
                                   {"y": yt, "scores": st, "family": b["fam_test"]}, seed=seed)
                t = res["test"]
                rows.append({"model": name, "seed": seed,
                             **{k: t[k] for k in ("family_macro_recall", "family_macro_recall_min10",
                                                  "sample_recall", "fpr", "auroc")}})
                if "+" in name:
                    (out / f"{args.split}_{name}_s{seed}.json").write_text(json.dumps(res, indent=1))
    df = pd.DataFrame(rows).drop_duplicates(["model", "seed"])
    df.to_csv(out / f"{args.split}_runs.csv", index=False)
    agg = df.groupby("model").agg(["mean", "std"]).drop(columns="seed")
    agg.columns = [f"{a}_{b}" for a, b in agg.columns]
    agg.round(4).to_csv(out / f"{args.split}_summary.csv")
    print(df.pivot(index="model", columns="seed", values="family_macro_recall").round(3))
    print(agg[["family_macro_recall_mean", "family_macro_recall_std", "family_macro_recall_min10_mean",
               "sample_recall_mean", "fpr_mean"]].round(3))


if __name__ == "__main__":
    main()
