"""Aggregate a summary.csv over seeds: mean ± std per (split, model).

Usage: python src/zeroday/aggregate.py [experiments/zeroday/baselines/summary.csv]
Writes <same folder>/table_mean_std.csv and prints a compact table.
"""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
METRICS = ["family_macro_recall", "family_macro_recall_min10", "sample_recall", "test_fpr",
           "auroc", "oracle_recall_at_fpr", "families_fully_missed", "default_thr_fpr"]


def main():
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "experiments/zeroday/baselines/summary.csv"
    df = pd.read_csv(path)
    metrics = [m for m in METRICS if m in df]
    grouped = df.groupby(["split", "model"])[metrics]
    mean, std, n = grouped.mean(), grouped.std(), grouped.size().rename("seeds")
    table = mean.round(4).astype(str) + " ± " + std.round(4).astype(str)
    table = table.join(n)
    table.to_csv(path.parent / "table_mean_std.csv")
    order = mean.sort_values(["split", "family_macro_recall"], ascending=[True, False]).index
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(table.loc[order].to_string())


if __name__ == "__main__":
    main()
