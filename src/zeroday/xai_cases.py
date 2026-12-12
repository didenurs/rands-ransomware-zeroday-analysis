"""Case-study tables for selected test reports, from the output of xai.py.

Picks, for one seed: a typical true positive from the largest test family, a true positive whose
decision flips when its most important category is removed (the guideline's numeric example),
the missed ransomware report closest to the threshold, and the highest-scoring benign false alarm.
Each case gets a per-category table: event count, logit after removing the category, logit drop,
whether the decision flips, and similarity to the nearest ransomware / benign prototype.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

EXP = Path(__file__).resolve().parents[2] / "experiments" / "zeroday" / "xai"


def pick(z):
    base, thr, group, fam = z["base"], float(z["threshold"]), z["group"], z["family"]
    drop = np.nan_to_num(z["drop"], nan=-np.inf)
    cases = {}
    tp = np.where(group == "TP")[0]
    largest = pd.Series(fam[tp]).value_counts().index[0]
    idx = tp[fam[tp] == largest]
    cases[f"TP typical ({largest})"] = idx[np.argsort(base[idx])[len(idx) // 2]]
    flips = tp[(base[tp] - drop[tp].max(1)) <= thr]
    cases["TP, flips when top category removed"] = flips[np.argsort(drop[flips].max(1))[len(flips) // 2]]
    fn = np.where(group == "FN")[0]
    cases["FN closest to threshold"] = fn[np.argmax(base[fn])]
    fp = np.where(group == "FP")[0]
    cases["FP highest score"] = fp[np.argmax(base[fp])]
    return cases


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run", default="guide_t64num_k4")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    out = EXP / args.run
    z = np.load(out / f"s{args.seed}_per_report.npz", allow_pickle=True)
    cats, thr = list(z["categories"]), float(z["threshold"])
    rows, lines = [], [f"# XAI case studies ({args.run}, seed {args.seed}, threshold {thr:.3f})", ""]
    for label, i in pick(z).items():
        base = float(z["base"][i])
        lines += [f"## {label}", f"family={z['family'][i]}  sha256={z['sha256'][i][:16]}...  "
                  f"logit={base:.3f}  decision={'ransomware' if base > thr else 'benign'}", "",
                  "| category | events | logit after removal | drop | flips | sim ransomware | sim benign |",
                  "|---|---|---|---|---|---|---|"]
        order = np.argsort(-np.nan_to_num(z["drop"][i], nan=-np.inf))
        for j in order:
            d = z["drop"][i, j]
            row = {"case": label, "family": z["family"][i], "sha256": z["sha256"][i], "base_logit": base,
                   "category": cats[j], "events": int(z["counts"][i, j]),
                   "logit_after": base - d if np.isfinite(d) else np.nan, "drop": d,
                   "flips": bool(np.isfinite(d) and (base > thr) != (base - d > thr)),
                   "sim_ransomware": float(z["sim_r"][i, j]), "sim_benign": float(z["sim_b"][i, j])}
            rows.append(row)
            if not np.isfinite(d):
                lines.append(f"| {cats[j]} | 0 | not observed | | | {row['sim_ransomware']:.2f} | {row['sim_benign']:.2f} |")
            else:
                lines.append(f"| {cats[j]} | {row['events']} | {row['logit_after']:.2f} | {d:.2f} | "
                             f"{'yes' if row['flips'] else ''} | {row['sim_ransomware']:.2f} | {row['sim_benign']:.2f} |")
        lines.append("")
    pd.DataFrame(rows).to_csv(out / f"cases_s{args.seed}.csv", index=False)
    (out / f"cases_s{args.seed}.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
