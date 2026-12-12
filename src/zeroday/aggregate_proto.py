"""Compare prototype-model runs with the TF-IDF baselines on the same split seeds.

Usage: python src/zeroday/aggregate_proto.py [split]   (default exe_allfam)
Reads experiments/zeroday/proto/<split>_<variant>_s<seed>[_rerun]/results.json and
experiments/zeroday/baselines/summary.csv. Writes experiments/zeroday/proto/<split>_comparison.csv.
"""
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
PROTO = ROOT / "experiments" / "zeroday" / "proto"
VARIANTS = {"proto_out": "Prototype (family-out)", "proto_in": "Prototype (family-in)",
            "linear": "Same encoder + linear head"}
METRICS = ["family_macro_recall", "family_macro_recall_min10", "sample_recall", "test_fpr",
           "auroc", "oracle_recall_at_fpr", "families_fully_missed"]


def main():
    split = sys.argv[1] if len(sys.argv) > 1 else "exe_allfam"
    rows = []
    for variant, label in VARIANTS.items():
        for seed in range(3):
            run = PROTO / f"{split}_{variant}_s{seed}_rerun"
            if not (run / "results.json").exists():
                run = PROTO / f"{split}_{variant}_s{seed}"
            if not (run / "results.json").exists():
                print(f"missing: {run.name}")
                continue
            t = json.loads((run / "results.json").read_text(encoding="utf-8"))["test"]
            rows.append({"model": label, "seed": seed, "family_macro_recall": t["family_macro_recall"],
                         "family_macro_recall_min10": t["family_macro_recall_min10"],
                         "sample_recall": t["sample_recall"], "test_fpr": t["fpr"], "auroc": t["auroc"],
                         "oracle_recall_at_fpr": t["oracle_recall_at_target_fpr"],
                         "families_fully_missed": t["families_fully_missed"]})
    base = pd.read_csv(ROOT / "experiments" / "zeroday" / "baselines" / "summary.csv")
    base = base[base.split == split]
    for _, r in base.iterrows():
        rows.append({"model": f"TF-IDF {r.model}", "seed": r.seed,
                     **{m: r[m] for m in METRICS}})
    df = pd.DataFrame(rows)
    df.to_csv(PROTO / f"{split}_comparison.csv", index=False)

    g = df.groupby("model")[METRICS]
    table = (g.mean().round(3).astype(str) + " ± " + g.std().round(3).astype(str))
    table = table.loc[g.mean().sort_values("family_macro_recall", ascending=False).index]
    with pd.option_context("display.width", 250, "display.max_columns", 20):
        print(table.to_string())

    # Paired per-seed difference against the best baseline (same split seed).
    ref = df[df.model == "TF-IDF LinearSVM"].set_index("seed")["family_macro_recall"]
    print("\nPaired difference in family-macro recall vs TF-IDF LinearSVM (per seed):")
    for label in VARIANTS.values():
        cur = df[df.model == label].set_index("seed")["family_macro_recall"]
        diff = (cur - ref).dropna()
        print(f"  {label:30s} " + "  ".join(f"s{s}:{d:+.3f}" for s, d in diff.items())
              + f"   mean {diff.mean():+.3f}")


if __name__ == "__main__":
    main()
