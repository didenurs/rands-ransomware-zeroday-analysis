import streamlit as st
import pandas as pd
import numpy as np
import json
import os
import sys
import time
import joblib
import xgboost as xgb
import plotly.express as px
import plotly.graph_objects as go

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if os.path.join(PROJECT_ROOT, "src") not in sys.path:
    sys.path.append(os.path.join(PROJECT_ROOT, "src"))

from tokenizer import extract_tokens_from_json

st.set_page_config(
    page_title="RanDS Ransomware Detection & Zero-Day Analysis",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Cyber Dark CSS
st.markdown("""
<style>
    /* theme-neutral: translucent grey works on both the light and the dark Streamlit theme;
       text keeps the theme's own colour */
    .stMetric {
        background: rgba(128, 128, 128, 0.08);
        border: 1px solid rgba(128, 128, 128, 0.25);
        border-radius: 12px;
        padding: 16px;
    }
    .status-badge-ransom {
        background-color: #ef4444;
        color: white;
        padding: 8px 18px;
        border-radius: 20px;
        font-weight: 700;
        font-size: 15px;
        display: inline-block;
        box-shadow: 0 0 15px rgba(239, 68, 68, 0.4);
    }
    .status-badge-benign {
        background-color: #10b981;
        color: white;
        padding: 8px 18px;
        border-radius: 20px;
        font-weight: 700;
        font-size: 15px;
        display: inline-block;
        box-shadow: 0 0 15px rgba(16, 185, 129, 0.4);
    }
    .card-box {
        background: rgba(128, 128, 128, 0.08);
        border: 1px solid rgba(128, 128, 128, 0.25);
        border-radius: 12px;
        padding: 20px;
        margin-bottom: 20px;
    }
</style>
""", unsafe_allow_html=True)

DATA_DIR = os.path.join(PROJECT_ROOT, "data_new")
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "experiments")
MODELS_DIR = os.path.join(OUTPUT_DIR, "models")
DEMO_DIR = os.path.join(PROJECT_ROOT, "demo_samples")
COMP_FILE = os.path.join(OUTPUT_DIR, "all_experiments_comparison.json")
SPLIT1_CSV = os.path.join(DATA_DIR, "split_scenario1.csv")
SPLIT2_CSV = os.path.join(DATA_DIR, "split_scenario2.csv")
SC1_FILE = os.path.join(OUTPUT_DIR, "results_Scenario_1_Known_Family.json")
SC2_FILE = os.path.join(OUTPUT_DIR, "results_Scenario_2_Zero_Day.json")

def load_data():
    comp_data = {}
    if os.path.exists(COMP_FILE):
        try:
            with open(COMP_FILE, 'r') as f:
                comp_data = json.load(f)
        except Exception:
            pass
            
    if not comp_data:
        if os.path.exists(SC1_FILE):
            try:
                with open(SC1_FILE, 'r') as f:
                    comp_data['Scenario_1_Known_Family'] = json.load(f)
            except Exception:
                pass
        if os.path.exists(SC2_FILE):
            try:
                with open(SC2_FILE, 'r') as f:
                    comp_data['Scenario_2_Zero_Day'] = json.load(f)
            except Exception:
                pass
                
    df_sp1 = pd.read_csv(SPLIT1_CSV) if os.path.exists(SPLIT1_CSV) else None
    df_sp2 = pd.read_csv(SPLIT2_CSV) if os.path.exists(SPLIT2_CSV) else None
    return (comp_data if comp_data else None), df_sp1, df_sp2

@st.cache_resource
def load_inference_pipeline(scenario_key="Scenario_2_Zero_Day"):
    """
    Loads the trained TF-IDF vectorizer and trained models from disk for real-time inference.
    """
    tfidf_path = os.path.join(MODELS_DIR, f"tfidf_{scenario_key}.joblib")
    svm_path = os.path.join(MODELS_DIR, f"svm_{scenario_key}.joblib")
    lr_path = os.path.join(MODELS_DIR, f"lr_{scenario_key}.joblib")
    rf_path = os.path.join(MODELS_DIR, f"rf_{scenario_key}.joblib")
    xgb_path = os.path.join(MODELS_DIR, f"xgb_{scenario_key}.json")

    tfidf = joblib.load(tfidf_path)
    models = {
        "Linear SVM (Calibrated)": joblib.load(svm_path),
        "Logistic Regression": joblib.load(lr_path),
        "Random Forest": joblib.load(rf_path)
    }
    if os.path.exists(xgb_path):
        xgb_model = xgb.XGBClassifier()
        xgb_model.load_model(xgb_path)
        models["XGBoost"] = xgb_model

    return tfidf, models

def render_baseline():
    comp_data, df_sp1, df_sp2 = load_data()

    st.header("Baseline study: TF-IDF models (known-family and unseen-family scenarios)")
    st.info("This section shows the TF-IDF models of the earlier stage of the thesis as a baseline: all RanDS labels, random (Scenario 1) and family-disjoint (Scenario 2) splits, 0.5 probability threshold. The main results are in the 'Unseen family detection' section, where the threshold is set for a 1% false alarm rate.")


    if st.sidebar.button("Refresh Results", use_container_width=True):
        st.rerun()

    has_sc1 = comp_data is not None and 'Scenario_1_Known_Family' in comp_data
    has_sc2 = comp_data is not None and 'Scenario_2_Zero_Day' in comp_data

    st.sidebar.markdown(f"""
    **Training Status:**
    - **Scenario 1 (Known Family):** {'Completed' if has_sc1 else 'In Progress'}
    - **Scenario 2 (Zero-Day):** {'Completed' if has_sc2 else 'Training...'}

    **Dataset:** RanDS PE Behavioral Activities  
    **Total Samples:** 82,840  
    - **Ransomware:** 51,985 (462 Families)  
    - **Benign:** 30,855  
    **Representation:** 15,000-Dimensional TF-IDF  
    """)

    tabs = st.tabs([
        "📊 Dataset & Splits (EDA)",
        "📈 Model Performance Comparison",
        "🎯 Detailed Model Inspection & CM",
        "⚡ Live Test & Threat Inspection Simulator"
    ])

    # ================= TAB 1: DATASET & SPLITS =================
    with tabs[0]:
        st.header("1. Dataset Structure and Split Scenarios")
        st.markdown("""
        The RanDS dataset contains 16 behavioural activity categories extracted from the raw JSON files 
        (API calls, registry operations, deleted/created files, mutexes, network traffic, etc.).
        """)
    
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Total Samples", "82,840", "100%")
        with col2:
            st.metric("Ransomware", "51,985", "62.76%")
        with col3:
            st.metric("Benign", "30,855", "37.24%")
        with col4:
            st.metric("Ransomware Families", "462 Families", "Long-Tail Distribution")
        
        st.markdown("---")
        c1, c2 = st.columns(2)
        with c1:
            st.subheader("Scenario 1: Known Families (Known Family Split)")
            st.markdown("""
            * **Setup:** The samples of each of the 462 families are randomly split into 70% training, 15% validation and 15% test.
            * **Goal:** To measure how well the model recognises new variants of known families.
            * **Distribution:** Train: 58,012 | Val: 12,411 | Test: 12,417
            """)
            if df_sp1 is not None:
                fig1 = px.pie(df_sp1, names='Split', title='Scenario 1 Split Ratios', color='Split',
                              color_discrete_map={'train': '#3b82f6', 'val': '#f59e0b', 'test': '#10b981'})
                st.plotly_chart(fig1, use_container_width=True)
            
        with c2:
            st.subheader("Scenario 2: Unseen Families (Zero-Day Disjoint Split)")
            st.markdown("""
            * **Setup:** Families are not divided; 70% of all samples are assigned to training (324 families), 15% to validation (69 families) and 15% to test (69 families).
            * **Zero-Day Guarantee:** The 69 test families were NEVER SEEN in training (100% disjoint).
            * **Distribution:** Train: 57,987 (36,389 ran + 21,598 ben) | Val: 12,426 | Test: 12,427
            """)
            if df_sp2 is not None:
                fig2 = px.pie(df_sp2, names='Split', title='Scenario 2 Split Ratios (exact 70%/15%/15%)', color='Split',
                              color_discrete_map={'train': '#8b5cf6', 'val': '#ec4899', 'test': '#06b6d4'})
                st.plotly_chart(fig2, use_container_width=True)
            
        if df_sp1 is not None:
            st.subheader("Distribution of the 20 Largest Ransomware Families")
            top_fams = df_sp1[df_sp1['Label'] == 1]['Family'].value_counts().head(20).reset_index()
            top_fams.columns = ['Family', 'Samples']
            fig_bar = px.bar(top_fams, x='Family', y='Samples', color='Samples',
                             color_continuous_scale='Viridis', text='Samples')
            st.plotly_chart(fig_bar, use_container_width=True)

    # ================= TAB 2: MODEL PERFORMANCE =================
    with tabs[1]:
        st.header("2. Model Performance Comparison")
    
        if comp_data is None:
            st.info("Model training is in progress. The results will appear here when the first scenario is completed.")
        else:
            avail_scenarios = list(comp_data.keys())
            if len(avail_scenarios) > 1:
                mode = st.radio("Select Comparison Mode:", 
                                ["Side by Side (Scenario 1 vs Scenario 2)", 
                                 "Scenario 1 Only (Known Family)", 
                                 "Scenario 2 Only (Zero-Day)"], horizontal=True)
            else:
                mode = "Scenario 1 Only (Known Family)"
                st.success("**Scenario 1 (Known Families)** results loaded successfully!")
            
            filtered_data = {}
            if "Side by Side" in mode:
                filtered_data = comp_data
            elif "Scenario 1" in mode:
                if 'Scenario_1_Known_Family' in comp_data:
                    filtered_data['Scenario_1_Known_Family'] = comp_data['Scenario_1_Known_Family']
            else:
                if 'Scenario_2_Zero_Day' in comp_data:
                    filtered_data['Scenario_2_Zero_Day'] = comp_data['Scenario_2_Zero_Day']
                
            rows = []
            for sc_name, m_dict in filtered_data.items():
                sc_label = "Scenario 1 (Known)" if "1" in sc_name else "Scenario 2 (Zero-Day)"
                for m_name, metrics in m_dict.items():
                    r = {'Scenario': sc_label, 'Model': m_name}
                    r.update({k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in metrics.items()})
                    rows.append(r)
            df_results = pd.DataFrame(rows)
        
            st.dataframe(df_results, use_container_width=True)
        
            chart_df = []
            for sc_name, m_dict in filtered_data.items():
                sc_label = "Scenario 1 (Known)" if "1" in sc_name else "Scenario 2 (Zero-Day)"
                for m_name, metrics in m_dict.items():
                    chart_df.append({
                        'Model': m_name,
                        'Scenario': sc_label,
                        'F1_Score': metrics.get('F1_Score', 0),
                        'Accuracy': metrics.get('Accuracy', 0),
                        'Precision': metrics.get('Precision', 0),
                        'Recall': metrics.get('Recall', 0),
                        'FPR': metrics.get('FPR', 0),
                        'ROC_AUC': metrics.get('ROC_AUC', 0)
                    })
            df_chart = pd.DataFrame(chart_df)
        
            col_m1, col_m2 = st.columns(2)
            with col_m1:
                fig_f1 = px.bar(df_chart, x='Model', y='F1_Score', color='Scenario', barmode='group',
                                title='F1-Score Comparison (Higher Is Better)', range_y=[0.7, 1.0])
                st.plotly_chart(fig_f1, use_container_width=True)
            with col_m2:
                fig_fpr = px.bar(df_chart, x='Model', y='FPR', color='Scenario', barmode='group',
                                 title='False Positive Rate (FPR - Lower Is Better)', range_y=[0, 0.15])
                st.plotly_chart(fig_fpr, use_container_width=True)
            
            st.subheader("Zero-Day Performance Loss (Degradation Analysis)")
            st.markdown("""
            When the models trained on known families meet a completely new, never-seen Zero-Day ransomware family, 
            their generalisation (Recall and F1) remains highly stable and the false positive rate (FPR) is kept around 2.3%.
            """)

    # ================= TAB 3: MODEL DETAILS =================
    with tabs[2]:
        st.header("3. Detailed Model Inspection & Confusion Matrix")
        if comp_data is not None:
            sel_sc = st.selectbox("Select Scenario:", list(comp_data.keys()))
            sel_model = st.selectbox("Select Model:", list(comp_data[sel_sc].keys()))
        
            m_info = comp_data[sel_sc][sel_model]
        
            cm_c1, cm_c2 = st.columns([1, 2])
            with cm_c1:
                st.subheader(f"{sel_model} Metric Card")
                st.metric("Accuracy", f"{m_info['Accuracy']*100:.2f}%")
                st.metric("Precision", f"{m_info['Precision']*100:.2f}%")
                st.metric("Recall (Sensitivity)", f"{m_info['Recall']*100:.2f}%")
                st.metric("F1-Score", f"{m_info['F1_Score']*100:.2f}%")
                st.metric("FPR (False Positive Rate)", f"{m_info['FPR']*100:.2f}%")
                st.metric("ROC-AUC", f"{m_info['ROC_AUC']:.4f}")
            
            with cm_c2:
                st.subheader("Confusion Matrix")
                tp = m_info['TP']
                fp = m_info['FP']
                tn = m_info['TN']
                fn = m_info['FN']
            
                total_benign = tn + fp
                total_ransom = fn + tp
                tn_pct = (tn / total_benign) * 100 if total_benign > 0 else 0
                fp_pct = (fp / total_benign) * 100 if total_benign > 0 else 0
                fn_pct = (fn / total_ransom) * 100 if total_ransom > 0 else 0
                tp_pct = (tp / total_ransom) * 100 if total_ransom > 0 else 0
            
                z = [[tn, fp], [fn, tp]]
                text = [
                    [f"<b>TN: {tn:,}</b><br><span style='font-size:13px;'>True Benign ({tn_pct:.1f}%)</span>",
                     f"<b>FP: {fp:,}</b><br><span style='font-size:13px;'>False Alarm ({fp_pct:.1f}%)</span>"],
                    [f"<b>FN: {fn:,}</b><br><span style='font-size:13px;'>Missed Threat ({fn_pct:.1f}%)</span>",
                     f"<b>TP: {tp:,}</b><br><span style='font-size:13px;'>True Detection ({tp_pct:.1f}%)</span>"]
                ]
            
                colorscale = [
                    [0.0, '#1e293b'],
                    [0.1, '#1e3a5f'],
                    [0.5, '#1d4ed8'],
                    [1.0, '#38bdf8']
                ]
            
                fig_cm = go.Figure(data=go.Heatmap(
                    z=z,
                    x=['Predicted: Benign (0)', 'Predicted: Ransomware (1)'],
                    y=['Actual: Benign (0)', 'Actual: Ransomware (1)'],
                    text=text,
                    texttemplate="%{text}",
                    textfont={"size": 16, "color": "#ffffff", "family": "Inter, sans-serif"},
                    colorscale=colorscale,
                    showscale=False,
                    hoverinfo='none'
                ))
                fig_cm.update_layout(
                    height=420,
                    margin=dict(t=30, b=30, l=30, r=30),
                    paper_bgcolor='rgba(0,0,0,0)',
                    plot_bgcolor='rgba(0,0,0,0)',
                    yaxis=dict(
                        autorange='reversed',
                        tickfont=dict(size=13, family='Inter, sans-serif'),  # colour follows the theme
                        gridcolor='rgba(128,128,128,0.15)'
                    ),
                    xaxis=dict(
                        tickfont=dict(size=13, family='Inter, sans-serif'),
                        gridcolor='rgba(128,128,128,0.15)',
                        side='bottom'
                    )
                )
                st.plotly_chart(fig_cm, use_container_width=True)
            
                st.markdown(f"""
                <div style='background: rgba(128, 128, 128, 0.08); border: 1px solid rgba(128, 128, 128, 0.25); border-radius: 8px; padding: 12px; font-size: 13px;'>
                    <b>Matrix Summary:</b> <b>{tn+tp:,}</b> of the <b>{tn+fp+fn+tp:,}</b> test samples are classified correctly 
                    (Accuracy: <b>{(tn+tp)/(tn+fp+fn+tp)*100:.2f}%</b>). 
                    There are only <b>{fp}</b> false alarms (FP) and <b>{fn}</b> missed threats (FN).
                </div>
                """, unsafe_allow_html=True)

    # ================= TAB 4: LIVE TEST & THREAT INSPECTION SIMULATOR =================
    with tabs[3]:
        st.header("4. Live Test & Real-Time Threat Inspector")
        st.markdown("""
        **Drag and drop** one of the **3 real behaviour reports** held out from the test set (the **WannaCry**, **Zero-Day** or **Benign** JSON file) 
        into the area below and click **Start Live Analysis**.  
        The system parses the file **live at that moment**, converts it into a **15,000-dimensional TF-IDF** vector and runs **real-time inference** with the trained models.
        """)

        with st.expander("Ready Test Files for Drag and Drop", expanded=False):
            st.caption(f"File location: `{DEMO_DIR}` — drag the files directly from the folder or download them here:")
            dcol1, dcol2, dcol3 = st.columns(3)
            sample_files = [
                ("1_WannaCry_Known_Family.json", "1. WannaCry (Known Family).json", dcol1),
                ("2_ZeroDay_Unseen_Family.json", "2. Zero-Day (Unseen Family).json", dcol2),
                ("3_Benign_System_File.json", "3. Benign (Benign File).json", dcol3),
            ]
            for fname, label, col_obj in sample_files:
                fpath = os.path.join(DEMO_DIR, fname)
                if os.path.exists(fpath):
                    with open(fpath, "rb") as fp_dl:
                        col_obj.download_button(
                            label=label,
                            data=fp_dl.read(),
                            file_name=fname,
                            mime="application/json",
                            use_container_width=True
                        )

        scenario_choice = st.radio(
            "Select Inference Scenario",
            options=["Scenario 1 — Known Families (Known-Family)", "Scenario 2 — Unseen Families (Zero-Day)"],
            index=1,
            horizontal=True,
            help="Scenario 1 models are trained to detect variants of known families, Scenario 2 models to detect zero-day families."
        )
        sc_key = "Scenario_1_Known_Family" if "Scenario 1" in scenario_choice else "Scenario_2_Zero_Day"

        uploaded_file = st.file_uploader(
            "Drag and Drop the Behavioural Analysis Report (.json) Here",
            type=["json"],
            help="Drag 1_WannaCry_Known_Family.json, 2_ZeroDay_Unseen_Family.json or 3_Benign_System_File.json from the demo_samples folder."
        )

        if uploaded_file is not None:
            st.info(f"**Uploaded file:** `{uploaded_file.name}` ({uploaded_file.size:,} bytes) — ready for live analysis.")

            if st.button("Start Live Analysis", type="primary", use_container_width=True):
                t_start = time.perf_counter()

                # 1. Live Tokenization & Regex Normalization
                raw_bytes = uploaded_file.getvalue()
                tokens_str = extract_tokens_from_json(raw_bytes)
                token_list = tokens_str.split() if tokens_str else []

                # Group extracted tokens by semantic prefix for display
                grouped_tokens = {
                    "API Calls (API:)": [],
                    "Registry (REG_CRE / REG_ACC)": [],
                    "File Actions (FILE_CRE / DEL / CHG / ACC)": [],
                    "Commands & Processes (CMD / PROC_CRE / KIL)": [],
                    "Mutexes & Modules (MUTEX / MOD)": [],
                    "Network & DNS (NET_IP / DNS)": []
                }
                for tok in token_list:
                    if tok.startswith("API:"):
                        grouped_tokens["API Calls (API:)"].append(tok)
                    elif tok.startswith("REG_"):
                        grouped_tokens["Registry (REG_CRE / REG_ACC)"].append(tok)
                    elif tok.startswith("FILE_"):
                        grouped_tokens["File Actions (FILE_CRE / DEL / CHG / ACC)"].append(tok)
                    elif tok.startswith("CMD:") or tok.startswith("PROC_"):
                        grouped_tokens["Commands & Processes (CMD / PROC_CRE / KIL)"].append(tok)
                    elif tok.startswith("MUTEX_") or tok.startswith("MOD:"):
                        grouped_tokens["Mutexes & Modules (MUTEX / MOD)"].append(tok)
                    elif tok.startswith("NET_") or tok.startswith("DNS:"):
                        grouped_tokens["Network & DNS (NET_IP / DNS)"].append(tok)

                # 2. Live TF-IDF Transformation & Model Inference
                tfidf_vec, live_models = load_inference_pipeline(sc_key)

                X_live = tfidf_vec.transform([tokens_str])
                active_vocab_features = X_live.nnz

                model_rows = []
                probs_list = []
                model_order = ["Linear SVM (Calibrated)", "XGBoost", "Logistic Regression", "Random Forest"]
                for m_name in model_order:
                    if m_name in live_models:
                        m_obj = live_models[m_name]
                        prob_ransom = float(m_obj.predict_proba(X_live)[0, 1]) * 100.0
                        probs_list.append(prob_ransom)
                        decision = "RANSOMWARE" if prob_ransom >= 50.0 else "BENIGN"
                        model_rows.append({
                            "Model": m_name,
                            "Ransomware Probability (%)": round(prob_ransom, 2),
                            "Decision": decision
                        })

                t_elapsed_ms = (time.perf_counter() - t_start) * 1000.0
                avg_prob = float(np.mean(probs_list)) if probs_list else 0.0
                primary_prob = model_rows[0]["Ransomware Probability (%)"] if model_rows else avg_prob

                st.markdown("---")
                # Top Live Telemetry Metrics
                mcol1, mcol2, mcol3, mcol4 = st.columns(4)
                mcol1.metric("Extracted Behaviour Tokens", f"{len(token_list):,}", "16 Categories")
                mcol2.metric("Matched TF-IDF Features", f"{active_vocab_features:,} / 15,000", "Leakage-Free Vocabulary")
                mcol3.metric("Mean Threat Probability", f"{avg_prob:.2f}%", f"Linear SVM: {primary_prob:.2f}%")
                mcol4.metric("Live Inference Time", f"{t_elapsed_ms:.1f} ms", "Real Time")

                st.subheader("Live Decision Engine Result:")
                if avg_prob >= 50.0:
                    badge_label = "ZERO-DAY RANSOMWARE - DANGEROUS" if sc_key == "Scenario_2_Zero_Day" else "RANSOMWARE - DANGEROUS"
                    st.markdown(f'<span class="status-badge-ransom">{badge_label} (Live Probability: {primary_prob:.2f}%)</span>', unsafe_allow_html=True)
                else:
                    st.markdown(f'<span class="status-badge-benign">BENIGN - SAFE SOFTWARE (Live Probability: {primary_prob:.2f}%)</span>', unsafe_allow_html=True)

                st.write("")
                res_col1, res_col2 = st.columns([1.15, 1])

                with res_col1:
                    st.markdown("#### Live Predictions of the Models")
                    p_df = pd.DataFrame(model_rows)
                    st.dataframe(p_df, use_container_width=True, hide_index=True)

                    fig_live = px.bar(
                        p_df,
                        x="Ransomware Probability (%)",
                        y="Model",
                        orientation="h",
                        color="Decision",
                        text="Ransomware Probability (%)",
                        range_x=[0, 105],
                        color_discrete_map={"RANSOMWARE": "#ef4444", "BENIGN": "#10b981"},
                        title="Live Ransomware Probability of the Models (%)"
                    )
                    fig_live.update_layout(height=280, margin=dict(t=40, b=20, l=20, r=20))
                    st.plotly_chart(fig_live, use_container_width=True)

                with res_col2:
                    st.markdown("#### Behavioural Traces Extracted Live from the File")
                    for cat_title, items in grouped_tokens.items():
                        unique_items = list(dict.fromkeys(items))
                        if unique_items:
                            preview = ", ".join(f"`{x}`" for x in unique_items[:6])
                            extra = f" *(+{len(unique_items)-6} more unique traces)*"if len(unique_items) > 6 else ""
                            st.markdown(f"* **{cat_title} ({len(items)} events):** {preview}{extra}")
                        else:
                            st.markdown(f"* **{cat_title}:** *No notable activity*")


st.sidebar.title("RanDS Ransomware Detection")
section = st.sidebar.radio("Section", ["Unseen family detection (prototype model)",
                                        "Baseline study: TF-IDF scenarios"])
st.title("Prototype-Based Detection of Unseen Ransomware Families")
st.caption("CSE492 Graduation Project | RanDS behaviour reports | CPU only")
if section.startswith("Unseen"):
    st.sidebar.markdown("""
**Main experiment:** verified ransomware families (227 families), EXE reports, family-disjoint split, 3 seeds

**Threshold:** 1% false alarm rate on validation benign reports

**Model on the platform:** prototype detector (family-out), seed 0
""")
    from web_zeroday import render as render_zeroday
    render_zeroday()
else:
    render_baseline()
