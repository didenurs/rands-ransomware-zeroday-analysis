"""Confusion matrix (TP, FP, TN, FN) and accuracy for every finished model, recomputed from the
saved validation/test scores with the same 1% FPR threshold protocol (no retraining).

Output: experiments/zeroday/confusion/{split}_runs.csv and {split}_summary.csv
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from ensemble import standardise
from evaluation import run_protocol

EXP = Path(__file__).resolve().parents[2] / "experiments" / "zeroday"
DEEP = {"Deep, linear head": "tune_linear_e30", "Prototype family-out (k=32)": "tune_proto_out_e30_k32",
        "Prototype family-out (k=8)": "tune_proto_out_e30", "Prototype family-in (k=8)": "tune_proto_in_e30",
        "Prototype family-out, no ranking loss (k=32)": "abl_norank_k32",
        "Prototype family-out (k=4, guideline)": "guide_k4",
        "Prototype family-out (k=4, 64 tokens + NUM, guideline)": "guide_t64num_k4",
        "Prototype family-in (k=4, 64 tokens + NUM, guideline)": "guide_t64num_k4_in",
        "Prototype family-out, no ranking loss (k=4, 64 tokens + NUM, guideline)": "guide_t64num_k4_norank",
        "Deep, linear head (64 tokens + NUM, guideline)": "guide_t64num_linear"}
ENSEMBLES = {"Ensemble: deep linear head + LinearSVM": "Deep, linear head",
             "Ensemble: deep linear head (64 tokens + NUM, guideline) + LinearSVM":
                 "Deep, linear head (64 tokens + NUM, guideline)",
             "Ensemble: prototype family-out (k=4, 64 tokens + NUM, guideline) + LinearSVM":
                 "Prototype family-out (k=4, 64 tokens + NUM, guideline)"}
BASELINES = ["LogisticRegression", "LinearSVM", "XGBoost", "RandomForest", "MLP_SVD"]
COLS = ["tp", "fp", "tn", "fn", "accuracy", "precision", "sample_recall", "f1", "fpr",
        "family_macro_recall", "auroc"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="exe_allfam")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--prefix", default="", help="run-name prefix, e.g. vrw_ for the exe_vrw runs")
    args = ap.parse_args()
    rows = []
    for seed in args.seeds:
        b = np.load(EXP / "baselines" / f"{args.split}_s{seed}_scores.npz", allow_pickle=True)
        val = {"y": b["y_val"], "family": b["fam_val"]}
        test = {"y": b["y_test"], "family": b["fam_test"]}
        scores = {f"TF-IDF {m}": (b[f"{m}_val"], b[f"{m}_test"]) for m in BASELINES}
        for name, run in DEEP.items():
            f = EXP / "proto" / f"{args.prefix}{run}_s{seed}" / "scores.npz"
            if f.exists():
                d = np.load(f, allow_pickle=True)
                assert (d["y_test"] == b["y_test"]).all()
                scores[name] = (d["val"], d["test"])
        sv_b, st_b = standardise(*map(np.asarray, scores["TF-IDF LinearSVM"]), b["y_val"])
        for ens, deep in ENSEMBLES.items():
            if deep in scores:
                sv_d, st_d = standardise(*[np.asarray(x, float) for x in scores[deep]], b["y_val"])
                scores[ens] = ((sv_b + sv_d) / 2, (st_b + st_d) / 2)
        for name, (sv, st) in scores.items():
            t = run_protocol({**val, "scores": sv}, {**test, "scores": st}, seed=seed)["test"]
            rows.append({"model": name, "seed": seed, **{c: t[c] for c in COLS}})
    df = pd.DataFrame(rows)
    out = EXP / "confusion"
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / f"{args.split}_runs.csv", index=False)
    summ = df.groupby("model", sort=False)[COLS].mean()
    summ["seeds"] = df.groupby("model", sort=False).size()
    summ = summ.round({c: 1 for c in ("tp", "fp", "tn", "fn")}).round(4)
    summ.to_csv(out / f"{args.split}_summary.csv")
    pd.set_option("display.width", 220)
    print(summ.to_string())


if __name__ == "__main__":
    main()
