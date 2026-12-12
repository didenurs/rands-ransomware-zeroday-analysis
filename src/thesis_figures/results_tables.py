"""Result tables (LaTeX) and the model comparison figure for Chapter 5 (Test and Results).

Tables are written in the same style as Table 1.1 in taslak.tex (vskip, caption, 11 pt tabular with
rules) to experiments/zeroday/thesis_tables/*.tex; a Markdown preview of all of them goes to
experiments/zeroday/thesis_tables.md. Every number is read from the saved experiment outputs.

  tab_main_results     verified families (exe_vrw): baselines, deep variants, ensembles
  tab_seed_ci          per-seed family-macro recall and test FPR with 95% bootstrap CIs
  tab_confusion        mean confusion matrix and derived metrics
  tab_default_thr      TF-IDF baselines at the default 0.5 threshold vs the 1% FPR threshold
  tab_all_labels       secondary analysis with all family labels (exe_allfam)
  tab_robustness       sensitivity checks (behaviour-selected families, empty-category masking,
                       telemetry-volume shortcut)
  tab_xai              removal test for the category explanations
  figure_model_comparison.png
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
EXP = ROOT / "experiments" / "zeroday"
THESIS = ROOT / "data" / "CSE 492 latex Format"
TAB = EXP / "thesis_tables"  # the thesis tex has these tables inline; kept as a record
SEEDS = (0, 1, 2)
BASELINES = {"LogisticRegression": "TF-IDF Logistic Regression", "LinearSVM": "TF-IDF Linear SVM",
             "XGBoost": "TF-IDF XGBoost", "RandomForest": "TF-IDF Random Forest", "MLP_SVD": "TF-IDF MLP (SVD)"}
DEEP = {"guide_t64num_k4": "Prototype, family-out (main)", "guide_t64num_k4_in": "Prototype, family-in",
        "guide_t64num_k4_norank": "Prototype, no ranking loss", "guide_t64num_linear": "Linear head (same encoder)"}
ENS = {"guide_t64num_k4": "Ensemble: prototype + Linear SVM", "guide_t64num_k4_norank": "Ensemble: no-ranking prototype + Linear SVM",
       "guide_t64num_linear": "Ensemble: linear head + Linear SVM"}
KEYS = ("family_macro_recall", "family_macro_recall_min10", "sample_recall", "auroc", "fpr")


def baseline_test(split, model, seed, which="calibrated"):
    m = json.loads((EXP / "baselines" / f"{split}_s{seed}.json").read_text())["models"][model]
    return m["calibrated"]["test"] if which == "calibrated" else m["default_threshold"]


def deep_test(run, seed):
    return json.loads((EXP / "proto" / f"{run}_s{seed}" / "results.json").read_text())["test"]


def ens_test(split, run, seed):
    return json.loads((EXP / "ensemble" / f"{split}_{run}+LinearSVM_s{seed}.json").read_text())["test"]


def collect(split, prefix):
    rows = []
    for key, name in BASELINES.items():
        rows.append(("TF-IDF baselines", name, [baseline_test(split, key, s) for s in SEEDS]))
    for key, name in DEEP.items():
        rows.append(("Deep models", name, [deep_test(prefix + key, s) for s in SEEDS]))
    for key, name in ENS.items():
        f = EXP / "ensemble" / f"{split}_{prefix + key}+LinearSVM_s0.json"
        if f.exists():
            rows.append(("Score-level ensembles", name, [ens_test(split, prefix + key, s) for s in SEEDS]))
    return rows


def ms(values, pct=False):
    v = np.array(values) * (100 if pct else 1)
    return f"{v.mean():.2f} $\\pm$ {v.std(ddof=1):.2f}" if pct else f"{v.mean():.3f} $\\pm$ {v.std(ddof=1):.3f}"


def table(name, caption, header, colspec, body, md_header, md_body):
    tex = ["\\begin{table}[htbp]", "\\vskip\\baselineskip", f"\\caption{{{caption}}}", "\\begin{center}",
           "\\fontsize{11}{11}\\selectfont", f"\\begin{{tabular}}{{{colspec}}} \\hline",
           " & ".join(f"\\textbf{{{h}}}" for h in header) + " \\\\ \\hline"]
    tex += [" & ".join(r) + " \\\\ \\hline" for r in body]
    tex += ["\\end{tabular}", f"\\label{{table:{name}}}", "\\end{center}", "\\end{table}", ""]
    (TAB / f"{name}.tex").write_text("\n".join(tex), encoding="utf-8")
    md = [f"### {name}: {caption}", "", "| " + " | ".join(md_header) + " |", "|" + "---|" * len(md_header)]
    md += ["| " + " | ".join(r) + " |" for r in md_body]
    return md + [""]


def metric_table(name, caption, rows):
    header = ["Model", "Family-macro recall", "Min-10 recall", "Sample recall", "AUROC", "Test FPR (\\%)"]
    body, md, group = [], [], None
    for g, model, res in rows:
        if g != group:
            body.append([f"\\multicolumn{{6}}{{|l|}}{{\\textit{{{g}}}}}"])
            md.append([f"*{g}*", "", "", "", "", ""])
            group = g
        cells = [ms([r[k] for r in res], pct=(k == "fpr")) for k in KEYS]
        body.append([model] + cells)
        md.append([model] + [c.replace(" $\\pm$ ", " ± ") for c in cells])
    return table(name, caption, header, "|p{5.0cm}|c|c|c|c|c|", body, [h.replace("\\%", "%") for h in header], md)


def seed_ci_table(split, prefix):
    header = ["Model", "Seed", "Family-macro recall [95\\% CI]", "Test FPR \\% [95\\% CI]", "Test families"]
    picks = [("TF-IDF Linear SVM", lambda s: baseline_test(split, "LinearSVM", s)),
             ("Prototype, family-out (main)", lambda s: deep_test(prefix + "guide_t64num_k4", s)),
             ("Ensemble: prototype + Linear SVM", lambda s: ens_test(split, prefix + "guide_t64num_k4", s))]
    body = []
    for name, get in picks:
        for s in SEEDS:
            t = get(s)
            ci, fci = t["family_macro_recall_ci"], t["fpr_ci"]
            body.append([name if s == 0 else "", str(s), f"{t['family_macro_recall']:.3f} [{ci[0]:.3f}, {ci[1]:.3f}]",
                         f"{100 * t['fpr']:.2f} [{100 * fci[0]:.2f}, {100 * fci[1]:.2f}]", str(t["n_families"])])
    return table("tab_seed_ci", "Results per split seed with 95\\% bootstrap confidence intervals (verified families).",
                 header, "|p{4.6cm}|c|c|c|c|", body, [h.replace("\\%", "%") for h in header], body)


def confusion_table(split, prefix):
    rows = [("TF-IDF Linear SVM", lambda s: baseline_test(split, "LinearSVM", s)),
            ("Prototype, family-out (main)", lambda s: deep_test(prefix + "guide_t64num_k4", s)),
            ("Prototype, family-in", lambda s: deep_test(prefix + "guide_t64num_k4_in", s)),
            ("Linear head", lambda s: deep_test(prefix + "guide_t64num_linear", s)),
            ("Ensemble: prototype + Linear SVM", lambda s: ens_test(split, prefix + "guide_t64num_k4", s))]
    header = ["Model", "TP", "FP", "TN", "FN", "Accuracy", "Precision", "Recall", "F1"]
    body = []
    for name, get in rows:
        t = [get(s) for s in SEEDS]
        m = lambda k: np.mean([x[k] for x in t])
        body.append([name, f"{m('tp'):.1f}", f"{m('fp'):.1f}", f"{m('tn'):.1f}", f"{m('fn'):.1f}",
                     f"{m('accuracy'):.3f}", f"{m('precision'):.3f}", f"{m('sample_recall'):.3f}", f"{m('f1'):.3f}"])
    return table("tab_confusion", "Mean confusion matrix over three seeds at the 1\\% FPR threshold (verified families).",
                 header, "|p{4.4cm}|c|c|c|c|c|c|c|c|", body, header, body)


def default_threshold_table(split):
    header = ["Model", "FPR at 0.5 (\\%)", "Recall at 0.5", "FPR at 1\\% threshold (\\%)", "Family-macro recall at 1\\% threshold"]
    body = []
    for key, name in BASELINES.items():
        d = [baseline_test(split, key, s, "default") for s in SEEDS]
        c = [baseline_test(split, key, s) for s in SEEDS]
        body.append([name, ms([x["fpr"] for x in d], True), ms([x["sample_recall"] for x in d]),
                     ms([x["fpr"] for x in c], True), ms([x["family_macro_recall"] for x in c])])
    md = [[c.replace(" $\\pm$ ", " ± ") for c in r] for r in body]
    return table("tab_default_thr", "TF-IDF baselines at the default 0.5 probability threshold and at the threshold set for 1\\% FPR on validation benign reports (verified families).",
                 header, "|p{4.2cm}|c|c|c|c|", body, [h.replace("\\%", "%") for h in header], md)


def robustness_table():
    r4 = pd.read_csv(EXP / "ensemble" / "exe_vrw_r4_sensitivity.csv").groupby("model")[["macro_all", "macro_without_r4"]].mean()
    tel = pd.read_csv(EXP / "telemetry" / "exe_vrw_shortcut_summary.csv").set_index(["features", "model"])
    mask = {k: np.mean([deep_test(k, s)["family_macro_recall"] for s in SEEDS]) for k in ("guide_t64num_k4", "guide_t64num_k4_mask")}
    rows = [["Families accepted by behaviour (R4) removed from test", "Prototype, family-out",
             f"{r4.loc['vrw_guide_t64num_k4', 'macro_all']:.3f}", f"{r4.loc['vrw_guide_t64num_k4', 'macro_without_r4']:.3f}"],
            ["Families accepted by behaviour (R4) removed from test", "Ensemble: prototype + Linear SVM",
             f"{r4.loc['vrw_guide_t64num_k4+LinearSVM', 'macro_all']:.3f}", f"{r4.loc['vrw_guide_t64num_k4+LinearSVM', 'macro_without_r4']:.3f}"],
            ["Empty categories masked (all labels)", "Prototype, family-out", f"{mask['guide_t64num_k4']:.3f}", f"{mask['guide_t64num_k4_mask']:.3f}"],
            ["Telemetry volume only (16 log event counts)", "XGBoost", "--", f"{tel.loc[('logcount16', 'XGBoost'), 'fam_mean']:.3f}"],
            ["Telemetry presence only (16 flags)", "XGBoost", "--", f"{tel.loc[('presence16', 'XGBoost'), 'fam_mean']:.3f}"]]
    header = ["Check", "Model", "Reference", "Check result"]
    return table("tab_robustness", "Sensitivity checks; family-macro recall at 1\\% FPR, mean of three seeds.",
                 header, "|p{5.6cm}|p{4.2cm}|c|c|", rows, header, rows)


def xai_table(run):
    f = pd.read_csv(EXP / "xai" / run / "faithfulness_runs.csv")
    f = f[f.group == "TP"].groupby(["method", "k"])[["mean_drop", "flip_rate"]].mean()
    names = {"occlusion": "Category removal ranking", "prototype": "Prototype similarity ranking", "random": "Random categories"}
    header = ["Removed categories chosen by", "Drop k=1", "Drop k=2", "Drop k=3", "Flipped k=1 (\\%)", "Flipped k=3 (\\%)"]
    body = [[n] + [f"{f.loc[(m, k), 'mean_drop']:.2f}" for k in (1, 2, 3)] +
            [f"{100 * f.loc[(m, 1), 'flip_rate']:.1f}", f"{100 * f.loc[(m, 3), 'flip_rate']:.1f}"] for m, n in names.items()]
    return table("tab_xai", "Removal test for the category explanations: mean logit drop on true positives when the top-k categories are hidden, and the share of decisions that change (verified families, three seeds).",
                 header, "|p{4.8cm}|c|c|c|c|c|", body, [h.replace("\\%", "%") for h in header], body)


def comparison_figure(rows):
    plt.rcParams.update({"font.family": "Times New Roman", "font.size": 12})
    colors = {"TF-IDF baselines": "#2a78d6", "Deep models": "#eb6834", "Score-level ensembles": "#1baf7a"}
    markers = {"TF-IDF baselines": "o", "Deep models": "s", "Score-level ensembles": "D"}
    fig, ax = plt.subplots(figsize=(10, 6.2))
    labels = []
    for i, (g, name, res) in enumerate(rows[::-1]):
        vals = [r["family_macro_recall"] for r in res]
        ax.plot([min(vals), max(vals)], [i, i], color="#bdbdbd", lw=2, zorder=1)
        ax.scatter(vals, [i] * 3, s=28, color=colors[g], alpha=0.55, zorder=2, edgecolor="white", lw=0.8)
        ax.scatter([np.mean(vals)], [i], s=90, color=colors[g], marker=markers[g], zorder=3, edgecolor="white", lw=1.5)
        ax.annotate(f"{np.mean(vals):.3f}", (max(vals), i), xytext=(8, 0), textcoords="offset points", va="center", size=10.5, color="#222222")
        labels.append(name)
    ax.set_yticks(range(len(labels)), labels, size=11)
    ax.set_xlabel("Family-macro recall at 1% FPR (small dots: seeds, large marker: mean)")
    ax.grid(axis="x", color="#d9d9d9", lw=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    handles = [plt.Line2D([], [], marker=markers[g], color=c, ls="", ms=9, label=g) for g, c in colors.items()]
    ax.legend(handles=handles, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, fontsize=10.5)
    ax.set_xlim(0.7, 1.0)
    fig.tight_layout()
    fig.savefig(THESIS / "figures" / "figure_model_comparison.png", dpi=250, bbox_inches="tight", facecolor="white")


def main():
    TAB.mkdir(exist_ok=True)
    main_rows = collect("exe_vrw", "vrw_")
    md = ["# Thesis tables (generated by src/thesis_figures/results_tables.py)", ""]
    md += metric_table("tab_main_results", "Test results on verified ransomware families (EXE, family-disjoint, three seeds; mean $\\pm$ standard deviation). The threshold is set for 1\\% FPR on validation benign reports.", main_rows)
    md += seed_ci_table("exe_vrw", "vrw_")
    md += confusion_table("exe_vrw", "vrw_")
    md += default_threshold_table("exe_vrw")
    md += metric_table("tab_all_labels", "Additional analysis with all family labels as provided by RanDS (EXE, family-disjoint, three seeds).", collect("exe_allfam", ""))
    md += robustness_table()
    md += xai_table("vrw_guide_t64num_k4")
    (EXP / "thesis_tables.md").write_text("\n".join(md), encoding="utf-8")
    comparison_figure(main_rows)
    print("\n".join(md))


if __name__ == "__main__":
    main()
