"""Telemetry coverage report and a "telemetry volume" shortcut test.

1. Coverage (guideline: a report needs >= 2 observed categories to be scored, otherwise it is
   insufficient_telemetry). Reports per split/class, how many categories are non-empty and how
   many reports would be insufficient.
2. Shortcut test: can a model that sees ONLY how much telemetry a report has (no tokens at all)
   detect unseen families? Feature sets: number of non-empty categories (1 feature), 16
   presence flags, 16 log1p record counts. Same family-disjoint splits, same 1% FPR protocol.
   If such a model came close to the real detectors, they could be relying on telemetry volume.

Output: experiments/zeroday/telemetry/{coverage.csv, fill_rate.csv, shortcut_runs.csv,
        shortcut_summary.csv}
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from data import load_split
from evaluation import run_protocol

ROOT = Path(__file__).resolve().parents[2]
EXP = ROOT / "experiments" / "zeroday"
MIN_CATEGORIES = 2


def features(counts):
    present = (counts > 0).astype(np.float32)
    return {"n_nonempty": present.sum(1, keepdims=True),
            "presence16": present,
            "logcount16": np.log1p(counts.astype(np.float32))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="exe_allfam")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    args = ap.parse_args()
    out = EXP / "telemetry"
    out.mkdir(parents=True, exist_ok=True)

    cov_rows, run_rows, fill = [], [], None
    for seed in args.seeds:
        parts, cats = load_split(args.split, seed)
        for name, p in parts.items():
            k = (p["counts"] > 0).sum(1)
            for label, cls in ((0, "benign"), (1, "ransomware")):
                kk = k[p["y"] == label]
                cov_rows.append({"seed": seed, "split": name, "class": cls, "reports": len(kk),
                                 "insufficient": int((kk < MIN_CATEGORIES).sum()),
                                 "coverage": float((kk >= MIN_CATEGORIES).mean()),
                                 "nonempty_mean": float(kk.mean()), "nonempty_min": int(kk.min()),
                                 "nonempty_median": float(np.median(kk))})
        if seed == args.seeds[0]:
            allc = np.concatenate([parts[s]["counts"] for s in parts])
            ally = np.concatenate([parts[s]["y"] for s in parts])
            fill = pd.DataFrame({"category": cats,
                                 "benign_%": ((allc[ally == 0] > 0).mean(0) * 100).round(1),
                                 "ransomware_%": ((allc[ally == 1] > 0).mean(0) * 100).round(1)})

        F = {s: features(parts[s]["counts"]) for s in parts}
        models = {
            "LR": lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
            "XGBoost": lambda: XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.1,
                                             n_jobs=8, eval_metric="logloss"),
        }
        for fs in ("n_nonempty", "presence16", "logcount16"):
            for mname, make in models.items():
                m = make().fit(F["train"][fs], parts["train"]["y"])
                score = (lambda X: m.decision_function(X)) if mname == "LR" else \
                        (lambda X: m.predict(X, output_margin=True))
                res = run_protocol({"y": parts["val"]["y"], "scores": score(F["val"][fs]),
                                    "family": parts["val"]["family"]},
                                   {"y": parts["test"]["y"], "scores": score(F["test"][fs]),
                                    "family": parts["test"]["family"]}, seed=seed)
                t = res["test"]
                run_rows.append({"features": fs, "model": mname, "seed": seed,
                                 **{x: t[x] for x in ("family_macro_recall", "family_macro_recall_min10",
                                                      "sample_recall", "fpr", "auroc")}})
                print(seed, fs, mname, round(t["family_macro_recall"], 3), round(t["auroc"], 3), flush=True)

    cov = pd.DataFrame(cov_rows)
    cov.to_csv(out / f"{args.split}_coverage.csv", index=False)
    fill.to_csv(out / "fill_rate.csv", index=False)
    runs = pd.DataFrame(run_rows)
    runs.to_csv(out / f"{args.split}_shortcut_runs.csv", index=False)
    summ = runs.groupby(["features", "model"]).agg(
        fam_mean=("family_macro_recall", "mean"), fam_std=("family_macro_recall", "std"),
        min10=("family_macro_recall_min10", "mean"), sample_recall=("sample_recall", "mean"),
        fpr=("fpr", "mean"), auroc=("auroc", "mean")).round(3)
    summ.to_csv(out / f"{args.split}_shortcut_summary.csv")
    print(cov.groupby(["split", "class"])[["reports", "insufficient", "coverage", "nonempty_mean",
                                           "nonempty_min"]].mean().round(2))
    print(summ)


if __name__ == "__main__":
    main()
