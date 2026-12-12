"""XAI summary figure and per-family explanation table (guideline prototype model, test set, 3 seeds).

  figure_xai_summary.png   (a) logit drop when the top-k categories are removed: occlusion ranking,
                           prototype-similarity ranking, random categories (mean +- seed sd);
                           (b) mean logit drop per category over true positives.
  experiments/zeroday/xai/<run>/per_family.csv   detection and top categories per test family

Inputs: experiments/zeroday/xai/<run>/ (from src/zeroday/xai.py)
Output: data/CSE 492 latex Format/figures/
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RUN = sys.argv[1] if len(sys.argv) > 1 else "guide_t64num_k4"  # e.g. vrw_guide_t64num_k4
XAI = ROOT / "experiments" / "zeroday" / "xai" / RUN
OUT = ROOT / "data" / "CSE 492 latex Format" / "figures"
plt.rcParams.update({"font.family": "Times New Roman", "font.size": 12})
INK, MUTED, GRID = "#222222", "#555555", "#d9d9d9"
SERIES = {"occlusion": ("#2a78d6", "o", "Category-removal ranking"),
          "prototype": ("#eb6834", "s", "Prototype-similarity ranking"),
          "random": ("#1baf7a", "^", "Random categories")}


def faithfulness_panel(ax):
    f = pd.read_csv(XAI / "faithfulness_runs.csv")
    f = f[f.group == "TP"]
    for method, (color, marker, label) in SERIES.items():
        g = f[f.method == method].groupby("k").mean_drop.agg(["mean", "std"])
        ax.errorbar(g.index, g["mean"], yerr=g["std"], color=color, marker=marker, ms=8, lw=2,
                    capsize=4, label=label)
        ax.annotate(f"{g['mean'].iloc[-1]:.2f}", (g.index[-1], g["mean"].iloc[-1]), xytext=(8, 0),
                    textcoords="offset points", va="center", color=INK, size=11)
    ax.set_xticks([1, 2, 3])
    ax.set_xlim(0.7, 3.5)
    ax.set_xlabel("Number of removed categories (k)")
    ax.set_ylabel("Mean logit drop (true positives)")
    ax.set_title("(a) Removal test", loc="left", size=12, weight="bold")
    ax.legend(frameon=False, loc="upper left", fontsize=10.5)


def importance_panel(ax):
    imp = pd.read_csv(XAI / "importance_runs.csv")
    tp = imp[imp.group == "TP"].groupby("category").mean_drop.agg(["mean", "std"]).sort_values("mean")
    y = np.arange(len(tp))
    ax.barh(y, tp["mean"], xerr=tp["std"], color="#2a78d6", height=0.7, edgecolor="white", lw=2,
            error_kw=dict(ecolor=MUTED, lw=1, capsize=2))
    ax.set_yticks(y, [c.replace("_", " ") for c in tp.index], size=10.5)
    ax.axvline(0, color=INK, lw=1)
    ax.set_xlabel("Mean logit drop when the category is removed")
    ax.set_title("(b) Category importance (true positives)", loc="left", size=12, weight="bold")


def per_family():
    rows = []
    for s in (0, 1, 2):
        z = np.load(XAI / f"s{s}_per_report.npz", allow_pickle=True)
        cats = list(z["categories"])
        pos = z["y"] == 1
        for fam in np.unique(z["family"][pos]):
            sel = pos & (z["family"] == fam)
            tp = sel & (z["group"] == "TP")
            mean_drop = np.nanmean(np.where(np.isfinite(z["drop"][tp]), z["drop"][tp], np.nan), 0) \
                if tp.any() else np.full(len(cats), np.nan)
            order = [cats[j] for j in np.argsort(-np.nan_to_num(mean_drop, nan=-np.inf))[:3]] if tp.any() else []
            rows.append({"seed": s, "family": fam, "samples": int(sel.sum()), "recall": float(tp.sum() / sel.sum()),
                         "top1": order[0] if order else "", "top2": order[1] if len(order) > 1 else "",
                         "top3": order[2] if len(order) > 2 else ""})
    df = pd.DataFrame(rows).sort_values(["seed", "samples"], ascending=[True, False])
    df.to_csv(XAI / "per_family.csv", index=False)
    return df


def main():
    fig, (a, b) = plt.subplots(1, 2, figsize=(12.5, 4.8), gridspec_kw={"width_ratios": [1, 1.15]})
    faithfulness_panel(a)
    importance_panel(b)
    for ax in (a, b):
        ax.grid(axis="x" if ax is b else "y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    fig.tight_layout()
    name = "figure_xai_summary.png" if RUN == "guide_t64num_k4" else f"figure_xai_summary_{RUN}.png"
    fig.savefig(OUT / name, dpi=250, bbox_inches="tight", facecolor="white")
    df = per_family()
    pd.set_option("display.width", 200)
    print(df.groupby("seed").head(8).to_string(index=False))


if __name__ == "__main__":
    main()
