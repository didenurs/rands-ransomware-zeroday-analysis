"""Zero-day section of the web platform: live analysis of one report with the prototype detector
and the results on verified ransomware families.

Every number shown here is read from saved experiment outputs (experiments/zeroday/platform/,
made by src/zeroday/platform_export.py) or computed live by src/zeroday/inference.py.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "zeroday"))
from inference import ZeroDayScorer  # noqa: E402

PLATFORM = ROOT / "experiments" / "zeroday" / "platform"
DEMO = ROOT / "demo_samples" / "zeroday"
REQ = ROOT / "experiments" / "zeroday" / "requirements"

# categorical slots 1-3 of the reference palette (validated all-pairs); orange = towards ransomware,
# blue = towards benign wherever a chart has a direction
BLUE, ORANGE, AQUA, GREY = "#257de0", "#f47230", "#00b894", "#9a9a9a"
CAT_EN = {
    "accessed_files": "Accessed files", "created_files": "Created files",
    "deleted_files": "Deleted files", "changed_files": "Changed files",
    "accessed_registry_keys": "Accessed registry keys", "created_registry_keys": "Created registry keys",
    "network_traffic_ips": "Network traffic (IP)", "network_dns_lookups": "DNS lookups",
    "created_process": "Created processes", "killed_process": "Killed processes",
    "processes_tree": "Process tree", "accessed_mutexes": "Accessed mutexes",
    "created_mutexes": "Created mutexes", "loaded_modules": "Loaded modules",
    "executed_commands": "Executed commands", "critical_api_calls": "Critical API calls",
}
CASE_EN = {
    "unseen_family_detected": "family never seen in training, detected by all three models",
    "decision_rests_on_one_category": "the decision rests on a single category",
    "missed_by_prototype_caught_by_ensemble": "missed by the prototype model, caught by the ensemble",
    "missed": "missed by all three models",
    "benign_false_alarm": "benign software, false alarm",
    "benign_correct": "benign software, correct decision",
}
MAIN_MODEL = "Prototype, family-out (main)"
GROUP_EN = {"TF-IDF baselines": "TF-IDF baselines", "Deep models": "Deep models",
            "Score-level ensembles": "Score-level ensembles (additional finding)"}
GROUP_COLOR = {"TF-IDF baselines": ORANGE, "Deep models": BLUE, "Score-level ensembles": AQUA}


@st.cache_resource(show_spinner="Loading the model...")
def scorer():
    return ZeroDayScorer()


@st.cache_data
def results():
    return json.loads((PLATFORM / "results.json").read_text(encoding="utf-8"))


@st.cache_data
def manifest():
    m = pd.read_csv(DEMO / "manifest.csv", keep_default_na=False)
    stem = m.file.str.replace(".json", "", regex=False)
    keys = sorted(CASE_EN, key=len, reverse=True)  # longest suffix first
    m["case_en"] = [CASE_EN[next(k for k in keys if s.endswith(k))] for s in stem]
    m["label_en"] = [f"{i + 1}. {(r.family + ': ') if r.family else ''}{r.case_en}" for i, r in m.iterrows()]
    return m


def cat_name(name):
    return CAT_EN.get(name, name)


# ---------------------------------------------------------------------------------------- live
def decision_card(col, title, subtitle, is_ransom, score, threshold, main=False):
    badge = "status-badge-ransom" if is_ransom else "status-badge-benign"
    word = "RANSOMWARE" if is_ransom else "BENIGN"
    with col:
        st.markdown(f"**{title}**" + (" &nbsp;·&nbsp; *main model*" if main else ""))
        st.caption(subtitle)
        st.markdown(f'<span class="{badge}">{"⚠" if is_ransom else "✓"} {word}</span>', unsafe_allow_html=True)
        st.markdown(f"Score **{score:.2f}** &nbsp; / &nbsp; threshold {threshold:.2f}")


FINAL_MODEL_EN = {"proto": "Prototype detector (main)", "svm": "TF-IDF Linear SVM", "ensemble": "Ensemble"}


def final_card(fin):
    """One decision from the three models: weighted mean of their 0-1 scores (weights from validation F1)."""
    word = "RANSOMWARE" if fin["ransomware"] else "BENIGN"
    badge = "status-badge-ransom" if fin["ransomware"] else "status-badge-benign"
    with st.container(border=True):
        st.markdown("#### Final decision")
        c1, c2 = st.columns([1, 2])
        with c1:
            st.markdown(f'<span class="{badge}">{"⚠" if fin["ransomware"] else "✓"} {word}</span>',
                        unsafe_allow_html=True)
            st.markdown(f"Final score **{fin['score']:.2f}**")
            st.caption(f"0 = benign, 1 = ransomware; above {fin['cutoff']:.1f} → ransomware")
        with c2:
            fig = go.Figure()
            fig.add_shape(type="line", x0=0, x1=1, y0=0, y1=0, line=dict(color=GREY, width=2))
            fig.add_vline(x=fin["cutoff"], line_width=1, line_dash="dot", line_color=GREY)
            for x in fin["parts"]:
                fig.add_trace(go.Scatter(
                    x=[x["p"]], y=[0], mode="markers", marker=dict(size=9, color="white", line=dict(color=GREY, width=2)),
                    hovertemplate=f"{FINAL_MODEL_EN[x['model']]}: {x['p']:.2f}<extra></extra>"))
            fig.add_trace(go.Scatter(
                x=[fin["score"]], y=[0], mode="markers+text", text=[f"{fin['score']:.2f}"], textposition="top center",
                marker=dict(size=18, color=ORANGE if fin["ransomware"] else BLUE, line=dict(color="white", width=2)),
                hovertemplate=f"Final score: {fin['score']:.2f}<extra></extra>"))
            for x, text, anchor in ((0, "benign", "left"), (1, "ransomware", "right")):
                fig.add_annotation(x=x, y=-0.65, text=text, showarrow=False, xanchor=anchor,
                                   font=dict(color=BLUE if x == 0 else ORANGE))
            fig.update_layout(height=120, margin=dict(t=25, b=30, l=10, r=10), showlegend=False,
                              xaxis=dict(range=[-0.03, 1.03], tickvals=[0, 0.5, 1], showgrid=False),
                              yaxis=dict(visible=False, range=[-1, 1.2]))
            st.plotly_chart(fig, width="stretch")
        rows = [{"Model": FINAL_MODEL_EN[x["model"]], "Score / threshold": f"{x['score']:.2f} / {x['threshold']:.2f}",
                 "0–1 score": f"{x['p']:.3f}", "Validation F1": f"{x['val_f1']:.3f}", "Weight": f"{x['weight']:.3f}",
                 "Weight × 0–1 score": f"{x['contribution']:.3f}"} for x in fin["parts"]]
        rows.append({"Model": "Final score (sum)", "Score / threshold": "", "0–1 score": "", "Validation F1": "",
                     "Weight": f"{sum(x['weight'] for x in fin['parts']):.3f}",
                     "Weight × 0–1 score": f"{fin['score']:.3f}"})
        st.markdown("**How the final score is computed**")
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        st.caption("Each model's score is mapped to 0–1 around its own threshold (a score at the threshold gives 0.5; "
                   "the scale is the spread of that model's scores on the benign validation reports). The weights are "
                   "proportional to each model's F1 on the validation set, whose ransomware families were not seen in "
                   "training. The final score is the weighted sum; above 0.5 the report is flagged as ransomware. "
                   "Grey circles on the line: the three models' 0–1 scores.")


def explanation_charts(res):
    ex = res["explanation"].copy()
    ex["Category"] = ex.category.map(cat_name)
    obs = ex[ex.observed & ex["drop"].notna()].sort_values("drop")
    thr, base = res["proto"]["threshold"], res["proto"]["logit"]

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("##### Category removal test")
        st.caption("Each observed category is hidden in turn and the score is computed again. Positive drop: the "
                   "category pushes the decision towards ransomware. ★ on a label: hiding that category changes "
                   "the decision.")
        if obs.empty:
            st.info("This report does not have enough categories for the removal test (at least 3 observed "
                    "categories are needed: after one is removed, at least 2 common categories must remain).")
        else:
            labels = [f"{k} ★" if f else k for k, f in zip(obs.Category, obs.flips)]
            fig = go.Figure(go.Bar(
                x=obs["drop"], y=labels, orientation="h",
                marker=dict(color=[ORANGE if d > 0 else BLUE for d in obs["drop"]], cornerradius=4),
                customdata=np.stack([obs.events, obs.logit_after], -1),
                hovertemplate="%{y}<br>Score drop: %{x:.2f}<br>Events: %{customdata[0]}"
                              "<br>Score after removal: %{customdata[1]:.2f}<extra></extra>"))
            fig.add_vline(x=0, line_width=1, line_color=GREY)
            fig.update_layout(height=60 + 26 * len(obs), margin=dict(t=10, b=40, l=10, r=10), bargap=0.25,
                              xaxis_title="Score drop (logit)", showlegend=False)
            st.plotly_chart(fig, width="stretch")
    with c2:
        st.markdown("##### Similarity to the nearest prototypes")
        st.caption("For each category, the cosine similarity of the report to the nearest ransomware prototype and "
                   "the nearest benign prototype. The prototypes were built from training families only.")
        sim = ex.assign(order=ex.sim_ransomware - ex.sim_benign).sort_values("order")
        fig = go.Figure()
        for col, name, color in (("sim_benign", "Benign prototype", BLUE),
                                 ("sim_ransomware", "Ransomware prototype", ORANGE)):
            fig.add_trace(go.Bar(x=sim[col], y=sim.Category + np.where(sim.observed, "", " (empty)"),
                                 orientation="h", name=name, marker=dict(color=color, cornerradius=4),
                                 hovertemplate="%{y}<br>" + name + ": %{x:.2f}<extra></extra>"))
        fig.update_layout(barmode="group", height=60 + 30 * len(sim), margin=dict(t=10, b=40, l=10, r=10),
                          bargap=0.3, bargroupgap=0.08, xaxis=dict(title="Cosine similarity", range=[-1, 1]),
                          legend=dict(orientation="h", y=1.02, x=0, yanchor="bottom"))
        st.plotly_chart(fig, width="stretch")

    if not obs.empty:
        top = obs.sort_values("drop", ascending=False).iloc[0]
        low = obs.sort_values("drop").iloc[0]
        change = f"hiding it changes the score from {base:.2f} to {top.logit_after:.2f}"
        if base > thr:
            text = f"The category that supports the ransomware decision most is **{top.Category}**: {change}"
            text += " and the decision **turns to benign**." if top.flips else "; the decision does not change."
        elif top["drop"] > 0:
            text = (f"The score is below the threshold ({thr:.2f}). The category that pushes the score towards "
                    f"ransomware most is **{top.Category}** ({change}); the one that pushes it towards benign "
                    f"most is **{low.Category}**.")
        else:
            text = (f"The score is below the threshold ({thr:.2f}) and no category pushes it towards ransomware; "
                    f"the one that pushes it towards benign most is **{low.Category}**.")
        st.markdown(text)

    table = ex[["Category", "events", "drop", "logit_after", "sim_ransomware", "sim_benign"]].rename(columns={
        "events": "Events", "drop": "Score drop", "logit_after": "Score after removal",
        "sim_ransomware": "Similarity: ransomware", "sim_benign": "Similarity: benign"})
    with st.expander("Category table (16 categories)"):
        st.dataframe(table.sort_values("Score drop", ascending=False).round(2), hide_index=True,
                     width="stretch")


def show_result(res, sc, name):
    p, s, e = res["proto"], res["svm"], res["ensemble"]
    t = res["timing_ms"]
    st.markdown("---")
    st.markdown("##### Decisions of the three models")
    c = st.columns(3)
    decision_card(c[0], "Prototype detector", "family-out, 4 prototypes per class", p["ransomware"], p["logit"],
                  p["threshold"], main=True)
    decision_card(c[1], "TF-IDF Linear SVM", "baseline model", s["ransomware"], s["score"], s["threshold"])
    decision_card(c[2], "Ensemble (additional finding)", "z-score mean of the two scores", e["ransomware"],
                  e["score"], e["threshold"])
    st.caption(f"The thresholds were set for a 1% false positive rate on the benign reports of the validation set "
               f"and then fixed. Analysis time **{t['total_ms']:.0f} ms** (reading and input {t['parse_ms']:.0f} ms, "
               f"prototype score and explanation {t['model_ms']:.0f} ms, TF-IDF and ensemble {t['baseline_ms']:.0f} ms). "
               f"Observed categories: {int((res['counts'] > 0).sum())}/16, total events: {int(res['counts'].sum()):,}.")
    final_card(res["final"])

    info = sc.lookup(res["content_hash"])
    with st.expander("Record in the dataset (for verification only; not given to the model)", expanded=True):
        if info is None:
            st.write("This report was not found in the RanDS dataset (the true label is unknown).")
        else:
            label = "Ransomware" if info["label"] == 1 else "Benign"
            fam = f" · family **{info['family']}**" if info["label"] == 1 else ""
            seen = ""
            if info["label"] == 1:
                seen = (" · this family **was seen in training**" if info["family_in_training"]
                        else " · this family **was never seen in training** (unseen family)")
            st.markdown(f"True label **{label}**{fam} · {info['year']} · split: **{info['split']}**{seen}")
            if info["split"] != "test":
                st.warning("This report is not in the test set; the result does not show unseen-family performance.")

    explanation_charts(res)

    ex = sc.examples(res["text"])
    obs = res["explanation"].dropna(subset=["drop"]).sort_values("drop", ascending=False).head(3)
    if len(obs):
        with st.expander("Example behaviours from the leading categories (normalised)"):
            for r in obs.itertuples():
                st.markdown(f"**{cat_name(r.category)}** ({r.events} events)")
                st.code("\n".join(ex[r.category]) or "-", language=None)


def live_tab():
    st.markdown("Select or upload a RanDS behaviour report (JSON). The report is parsed at that moment, divided "
                "into 16 categories and compared with prototypes built from the training families. The model and "
                "the thresholds come from the **verified families, split seed 0** experiment; the demo reports are "
                "from the test set of this split.")
    sc = scorer()
    m = manifest()
    source = st.radio("Report source", ["Demo reports", "Upload a file"], horizontal=True)
    raw, name = None, None
    if source == "Demo reports":
        choice = st.selectbox("Demo report", m.label_en.tolist())
        row = m[m.label_en == choice].iloc[0]
        raw, name = (DEMO / row.file).read_bytes(), row.file
    else:
        up = st.file_uploader("Drag and drop a behaviour report (.json)", type=["json"])
        with st.expander("Download the demo reports (for drag and drop)"):
            st.caption(f"Folder: {DEMO}")
            cols = st.columns(3)
            for i, r in m.iterrows():
                cols[i % 3].download_button(r.label_en, (DEMO / r.file).read_bytes(), file_name=r.file,
                                            mime="application/json", width="stretch", key=f"dl{i}")
        if up is not None:
            raw, name = up.getvalue(), up.name
    if raw is None:
        return
    try:
        res = sc.score(raw)
    except (ValueError, UnicodeDecodeError) as err:
        st.error(f"The file could not be read as a RanDS JSON report: {err}")
        return
    n_observed = int((np.asarray(res["counts"]) > 0).sum())
    if n_observed < 2:  # guideline: a prototype match needs at least two observed categories
        st.warning(f"**Insufficient telemetry:** events were found in only {n_observed} of the 16 behaviour categories. "
                   "No decision is given because the prototype comparison needs at least 2 common categories.")
        return
    show_result(res, sc, name)


# ------------------------------------------------------------------------------------- results
def fmt(values, pct=False):
    v = np.array(values, float) * (100 if pct else 1)
    return f"{v.mean():.2f} ± {v.std(ddof=1):.2f}" if pct else f"{v.mean():.3f} ± {v.std(ddof=1):.3f}"


def results_tab():
    r = results()
    which = st.radio("Label set", ["Verified ransomware families (main result)",
                                   "All RanDS labels (additional analysis)"], horizontal=True)
    verified = which.startswith("Verified")
    rows = r["verified" if verified else "all_labels"]
    st.caption("EXE reports, family-disjoint split (test families are not in training), 3 split seeds, mean ± "
               "standard deviation. The threshold was set for a 1% false positive rate on validation benign reports.")
    table = []
    for m in rows:
        s = m["seeds"]
        table.append({"Group": GROUP_EN[m["group"]], "Model": m["model"],
                      "Family-macro recall": fmt([x["family_macro_recall"] for x in s]),
                      "Min-10 recall": fmt([x["family_macro_recall_min10"] for x in s]),
                      "Sample recall": fmt([x["sample_recall"] for x in s]),
                      "AUROC": fmt([x["auroc"] for x in s]),
                      "Test FPR (%)": fmt([x["fpr"] for x in s], pct=True)})
    st.dataframe(pd.DataFrame(table), hide_index=True, width="stretch", height=36 * (len(table) + 1) + 4,
                 column_config={"Group": st.column_config.TextColumn(width=270),
                                "Model": st.column_config.TextColumn(width=280)})

    order = sorted(rows, key=lambda m: np.mean([x["family_macro_recall"] for x in m["seeds"]]))
    fig = go.Figure()
    for g in ("TF-IDF baselines", "Deep models", "Score-level ensembles"):
        sel = [m for m in order if m["group"] == g]
        fig.add_trace(go.Bar(
            x=[np.mean([x["family_macro_recall"] for x in m["seeds"]]) for m in sel],
            y=[m["model"] for m in sel], orientation="h", name=GROUP_EN[g],
            error_x=dict(array=[np.std([x["family_macro_recall"] for x in m["seeds"]], ddof=1) for m in sel],
                         color=GREY, thickness=1.2),
            marker=dict(color=GROUP_COLOR[g], cornerradius=4),
            hovertemplate="%{y}<br>Family-macro recall: %{x:.3f}<extra></extra>"))
    fig.update_layout(height=470, barmode="overlay", margin=dict(t=30, b=40, l=10, r=10),
                      xaxis=dict(title="Family-macro recall (1% FPR)", range=[0.6, 1.0]),
                      yaxis=dict(categoryorder="array", categoryarray=[m["model"] for m in order]),
                      legend=dict(orientation="h", y=1.02, x=0, yanchor="bottom"))
    st.plotly_chart(fig, width="stretch")

    st.markdown("#### Model details")
    names = [m["model"] for m in rows]
    default = names.index(MAIN_MODEL) if MAIN_MODEL in names else 0
    pick = st.selectbox("Model", names, index=default)
    s = rows[names.index(pick)]["seeds"]
    c1, c2 = st.columns([1.9, 1])
    with c1:
        st.dataframe(pd.DataFrame([{
            "Seed": i, "Family-macro recall [95% CI]":
                f"{x['family_macro_recall']:.3f} [{x['family_macro_recall_ci'][0]:.3f}, {x['family_macro_recall_ci'][1]:.3f}]",
            "Test FPR % [95% CI]": f"{100 * x['fpr']:.2f} [{100 * x['fpr_ci'][0]:.2f}, {100 * x['fpr_ci'][1]:.2f}]",
            "Families": x["n_families"], "Fully missed families": x["families_fully_missed"],
            "Precision": round(x["precision"], 3), "F1": round(x["f1"], 3)} for i, x in enumerate(s)]),
            hide_index=True, width="stretch")
        st.caption("In seed 0 the test FPR of the deep models is 1.5-2.2% (threshold shift from validation to "
                   "test); the threshold was not re-tuned and the value is reported as it is.")
    with c2:
        cm = {k: np.mean([x[k] for x in s]) for k in ("tn", "fp", "fn", "tp")}
        z = [[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]]
        text = [[f"TN<br>{cm['tn']:.0f}", f"FP<br>{cm['fp']:.0f}"], [f"FN<br>{cm['fn']:.0f}", f"TP<br>{cm['tp']:.0f}"]]
        fig = go.Figure(go.Heatmap(z=z, x=["Predicted: benign", "Predicted: ransomware"],
                                   y=["Actual: benign", "Actual: ransomware"],
                                   text=text, texttemplate="%{text}", colorscale=[[0, "#e8f1fc"], [1, BLUE]],
                                   showscale=False, xgap=2, ygap=2, hovertemplate="%{y} / %{x}: %{z:.1f}<extra></extra>"))
        fig.update_layout(height=280, margin=dict(t=30, b=10, l=10, r=10), yaxis=dict(autorange="reversed"),
                          title=dict(text="Confusion matrix (mean of 3 seeds)", font=dict(size=14)))
        st.plotly_chart(fig, width="stretch")

    if verified:
        st.markdown("#### Detection per test family (seed 0, models on the platform)")
        per = r["seed0_per_family"]
        fams = sorted(per["Prototype (family-out)"], key=lambda f: -per["Prototype (family-out)"][f][0])
        st.dataframe(pd.DataFrame([{
            "Family": f, "Reports": per["Prototype (family-out)"][f][0],
            "Prototype": per["Prototype (family-out)"][f][1] / per["Prototype (family-out)"][f][0],
            "TF-IDF Linear SVM": per["TF-IDF Linear SVM"][f][1] / per["TF-IDF Linear SVM"][f][0],
            "Ensemble": per["Ensemble"][f][1] / per["Ensemble"][f][0]} for f in fams]).round(3),
            hide_index=True, width="stretch", height=360)

    f = REQ / "nfr5_end_to_end.json"
    if f.exists():
        n = json.loads(f.read_text(encoding="utf-8"))
        e = n["end_to_end_ms"]
        st.markdown("#### Response time (NFR5)")
        st.caption(f"{n['reports']} random test reports, CPU only ({n['cpu']}): end-to-end median {e['median']:.0f} ms, "
                   f"95th percentile {e['p95']:.0f} ms, maximum {e['max']:.0f} ms; "
                   f"{100 * n['share_within_1s']:.0f}% of the reports were analysed in under 1 second.")


def render():
    tabs = st.tabs(["⚡ Live analysis", "📈 Results"])
    with tabs[0]:
        live_tab()
    with tabs[1]:
        results_tab()
