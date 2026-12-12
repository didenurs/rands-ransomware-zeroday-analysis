"""Figures for Chapter 1 (Introduction), drawn in the same grey-box style as the Analysis figures.

  figure_1_1_ransomware_stages.png  typical crypto-ransomware stages -> RanDS behaviour categories
  figure_1_2_zero_day_setting.png   family-disjoint evaluation and the 1% FPR threshold

Output: data/CSE 492 latex Format/figures/
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data" / "CSE 492 latex Format" / "figures"
plt.rcParams.update({"font.family": "Times New Roman", "font.size": 12})
PANEL, BOX, EDGE, DARK, MID = "#f2f2f2", "white", "#222222", "#555555", "#a6a6a6"


def box(ax, x, y, w, h, title, body=None, fill=BOX, title_size=13, body_size=11.5, lw=1.4):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.012",
                                fc=fill, ec=EDGE, lw=lw))
    if body:
        ax.text(x + w / 2, y + h * 0.72, title, ha="center", va="center", weight="bold", size=title_size)
        ax.text(x + w / 2, y + h * 0.36, body, ha="center", va="center", size=body_size, linespacing=1.35)
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center", weight="bold", size=title_size)


def arrow(ax, p, q, style="-|>", lw=1.4, ls="-"):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=14, lw=lw, color=EDGE, linestyle=ls))


def figure_1_1():
    fig, ax = plt.subplots(figsize=(13, 5.6))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    stages = [
        ("1. Execution", "process start,\nunpacking,\nmutex creation"),
        ("2. Persistence &\ndiscovery", "registry run keys,\nsystem and file\nenumeration"),
        ("3. Inhibit recovery", "shadow copy and\nbackup deletion\n(vssadmin, bcdedit)"),
        ("4. Encryption", "read, encrypt and\noverwrite / rename\nuser files"),
        ("5. Ransom note &\ncommunication", "note dropped on disk,\nC2 / key exchange"),
    ]
    categories = [
        "created processes\nprocess tree\ncreated mutexes\nloaded modules",
        "accessed registry keys\ncreated registry keys\naccessed files",
        "executed commands\ncreated processes\nkilled processes",
        "changed files\ncreated / deleted files\ncritical API calls",
        "created files\nDNS queries\nnetwork IP addresses",
    ]
    ax.add_patch(FancyBboxPatch((0.005, 0.50), 0.99, 0.47, boxstyle="round,pad=0,rounding_size=0.01",
                                fc=PANEL, ec=MID, lw=1))
    ax.text(0.02, 0.935, "Typical crypto-ransomware execution stages", weight="bold", size=14, va="center")
    ax.add_patch(FancyBboxPatch((0.005, 0.02), 0.99, 0.42, boxstyle="round,pad=0,rounding_size=0.01",
                                fc=PANEL, ec=MID, lw=1))
    ax.text(0.5, 0.05, "Where each stage appears in a sandbox behaviour report (RanDS categories)",
            weight="bold", size=14, va="center", ha="center")
    w, gap = 0.172, 0.026
    for i, ((title, body), cats) in enumerate(zip(stages, categories)):
        x = 0.022 + i * (w + gap)
        box(ax, x, 0.545, w, 0.33, title, body)
        box(ax, x, 0.10, w, 0.30, "", None)
        ax.text(x + w / 2, 0.25, cats, ha="center", va="center", size=11.5, linespacing=1.45)
        arrow(ax, (x + w / 2, 0.545), (x + w / 2, 0.405), style="-|>", lw=1.1, ls=(0, (4, 3)))
        if i < len(stages) - 1:
            arrow(ax, (x + w, 0.71), (x + w + gap, 0.71))
    fig.savefig(OUT / "figure_1_1_ransomware_stages.png", dpi=250, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def figure_1_2():
    fig = plt.figure(figsize=(13, 5.4))
    ax = fig.add_axes([0.0, 0.0, 0.56, 1.0])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.add_patch(FancyBboxPatch((0.01, 0.03), 0.98, 0.94, boxstyle="round,pad=0,rounding_size=0.015",
                                fc=PANEL, ec=MID, lw=1))
    ax.text(0.04, 0.91, "(a) Family-disjoint split", weight="bold", size=14, va="center")
    cols = [("Training", ["A", "B", "C", "D", "E"], "model training,\nprototype bank"),
            ("Validation", ["F", "G"], "threshold (1% FPR),\nmodel selection"),
            ("Test", ["H", "I"], "unseen families,\nfinal evaluation")]
    xs, cw = [0.05, 0.38, 0.70], 0.26
    for (name, fams, use), x in zip(cols, xs):
        box(ax, x, 0.10, cw, 0.72, "", None)
        ax.text(x + cw / 2, 0.76, name, ha="center", weight="bold", size=13.5)
        n = len(fams)
        fw = 0.042
        start = x + cw / 2 - (n * fw + (n - 1) * 0.008) / 2
        for j, f in enumerate(fams):
            fx = start + j * (fw + 0.008)
            ax.add_patch(FancyBboxPatch((fx, 0.58), fw, 0.10, boxstyle="round,pad=0,rounding_size=0.008",
                                        fc=DARK, ec=EDGE, lw=1))
            ax.text(fx + fw / 2, 0.63, f, ha="center", va="center", color="white", weight="bold", size=12)
        ax.text(x + cw / 2, 0.52, "ransomware families", ha="center", size=11, style="italic")
        ax.add_patch(FancyBboxPatch((x + 0.03, 0.38), cw - 0.06, 0.09,
                                    boxstyle="round,pad=0,rounding_size=0.008", fc="white", ec=EDGE, lw=1))
        ax.text(x + cw / 2, 0.425, "benign samples", ha="center", va="center", size=11.5)
        ax.text(x + cw / 2, 0.22, use, ha="center", va="center", size=11.5, linespacing=1.35)
    for x0, x1 in [(xs[0] + cw, xs[1]), (xs[1] + cw, xs[2])]:
        arrow(ax, (x0 + 0.004, 0.46), (x1 - 0.004, 0.46))
    ax.text(0.5, 0.055, "No family appears in more than one split", ha="center", size=11.5, style="italic")

    bx = fig.add_axes([0.62, 0.17, 0.36, 0.68])
    rng = np.random.default_rng(3)
    benign = rng.normal(-2.0, 1.0, 20000)
    ransom = rng.normal(2.2, 1.3, 20000)
    bins = np.linspace(-6, 7, 80)
    bx.hist(benign, bins, density=True, color="white", edgecolor=EDGE, lw=0.8, label="benign (validation)")
    bx.hist(ransom, bins, density=True, color=MID, edgecolor=EDGE, lw=0.8, alpha=0.9,
            label="ransomware (unseen)")
    thr = np.quantile(benign, 0.99)
    bx.axvline(thr, color=EDGE, lw=1.8, ls="--")
    bx.annotate("threshold:\n1% of validation\nbenign above", xy=(thr, 0.33), xytext=(thr + 1.6, 0.42),
                size=11, arrowprops=dict(arrowstyle="-|>", color=EDGE, lw=1))
    bx.set_xlabel("risk score")
    bx.set_ylabel("density")
    bx.set_yticks([])
    for s in ("top", "right"):
        bx.spines[s].set_visible(False)
    bx.set_ylim(0, 0.62)  # headroom so the legend does not cover the bars
    bx.legend(frameon=False, loc="upper left", fontsize=10.5)
    fig.text(0.62, 0.91, "(b) Decision threshold at 1% FPR", weight="bold", size=14)
    fig.text(0.62, 0.03, "Illustrative score distributions", size=10.5, style="italic")
    fig.savefig(OUT / "figure_1_2_zero_day_setting.png", dpi=250, bbox_inches="tight", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    figure_1_1()
    figure_1_2()
    print("saved to", OUT)
