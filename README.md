# Prototype-Based Detection of Unseen Ransomware Families

CSE492 graduation project by **Didenur Sezen**. Supervisor: Assist. Prof. Dr. Gizem Terci.

This project detects **ransomware families that were never seen during training** using Cuckoo Sandbox behaviour reports from the RanDS dataset. Each decision comes with an explanation that shows which behaviour categories it was based on. It also includes a web platform that analyses a single report live.

## Research question

1. **Detection:** Can unseen ransomware families be detected from sandbox behaviour reports while false alarms are kept at 1%?
2. **Explanation:** Can the detector show which behaviours each decision depends on?

## Method in short

- **Data:** [RanDS](https://ran-ds.com/) contains 82,840 Cuckoo Sandbox JSON reports. The 462 family labels were checked against the MISP ransomware galaxy and Malpedia, and 231 of them were verified as ransomware families. The main experiment uses EXE reports only, which leaves 227 families and 11,727 ransomware reports.
- **Representation:** Every report is split into 16 behaviour categories: files, registry, network, processes, mutexes, modules, commands and API calls.
- **Family-disjoint splits:** Each family appears in exactly one of training, validation and test. The splits are repeated with 3 seeds, and automatic checks confirm that no family, SHA-256 or report content is shared between them.
- **Protocol:** For every model, the threshold is set on validation benign reports at **1% FPR** and frozen. The test set is then scored once. The main metric is **family-macro recall**, the mean recall over test families, reported with 95% bootstrap confidence intervals.
- **Main model:** A prototype-based Transformer detector:
  - token embeddings are averaged per category (Deep Sets);
  - a 2-layer Transformer encoder relates the categories to each other;
  - each report is compared with the prototypes using cosine similarity;
  - training is episodic, with family-out episodes.
- **Baselines:** TF-IDF features (15,000) with Logistic Regression, Linear SVM, Random Forest, XGBoost and an MLP.
- **Explanation:** Each observed category is removed in turn and the drop in the logit is measured. A random-removal test checks that the explanations are faithful.

## Main results

Verified families, threshold at 1% FPR, mean ± std over 3 seeds:

| Model | Family-macro recall | Test FPR |
|---|---|---|
| TF-IDF Linear SVM (best single model) | 0.880 ± 0.060 | 1.08% |
| Prototype detector, family-out (main model) | 0.859 ± 0.071 | 1.37% |
| Prototype detector, family-in | 0.874 ± 0.048 | 1.20% |
| Ensemble: prototype + Linear SVM | **0.909 ± 0.048** | 1.27% |

- Unseen families can be detected at a 1% false alarm rate.
- Family-out episodic training did not improve on family-in training on this dataset, so the research question is answered negatively.
- The score-level ensemble beat both of its components on every seed.
- Removing the 3 most important categories lowers the logit by 3.91 on average, while removing 3 random categories lowers it by only 0.29.
- The platform analyses a report end to end in a median of 26 ms on CPU.

## Repository structure

```
src/
  tokenizer.py              JSON report -> 16-category tokens
  extract_all_tokens.py     tokenizes all RanDS reports into a cache
  create_splits.py          splits of the earlier TF-IDF study
  train_and_evaluate.py     8 TF-IDF models of the earlier study
  web_app.py                web platform (Streamlit), main entry point
  web_zeroday.py            zero-day section of the platform
  zeroday/
    verify_families.py, build_verified_families.py   verified ransomware families (rules R1-R5)
    build_dataset.py        model input (up to 64 tokens per category)
    make_splits.py          family-disjoint splits, 3 seeds
    evaluation.py           shared 1% FPR protocol, family-macro recall, bootstrap CIs
    run_baselines.py        TF-IDF baselines under the protocol
    proto.py                prototype-based Transformer detector
    ensemble.py             score-level ensemble
    xai.py, xai_cases.py    category-removal explanations
    inference.py            live scoring of one report for the platform
    platform_export.py      freezes the model and results used by the platform
    requirements_check.py, nfr5_end_to_end.py, telemetry_report.py, r4_sensitivity.py   checks
  thesis_figures/           figures and tables of the thesis
experiments/
  zeroday/                  all results of the main study (FREEZE.md lists them with SHA-256)
  models/                   models of the earlier TF-IDF study
demo_samples/
  zeroday/                  demo reports for the platform (+ ek/: extra cases)
build_graph.py, preprocess.py, run_experiments.py, ...   preliminary study on the RISS dataset
arsiv/                      additional experiments not used in the thesis
```

## Running the platform

Requires Python 3.12.

```
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
python -m streamlit run src\web_app.py
```

On Windows, `Platformu_Baslat.bat` does the same. The platform opens at `http://localhost:8501`. The sidebar has two sections:

- **Unseen family detection:** live analysis of one report, and the results on verified families.
- **Baseline study:** the earlier TF-IDF scenarios.

**Data:** The RanDS dataset and the files derived from it under `data_new/` are not included because of their size. Download the dataset from [ran-ds.com](https://ran-ds.com/), then run `src/extract_all_tokens.py`, `src/zeroday/build_dataset.py` and `src/zeroday/make_splits.py` to rebuild them. The live analysis needs `data_new/zeroday/meta.parquet` and the split files.

## Reference

S. Alzahrani, Y. Xiao and S. Asiri, "RanDS: A large-scale open dataset of raw binaries and extracted features for ransomware research", *Computers & Security*, vol. 167, 104909, 2026. [doi:10.1016/j.cose.2026.104909](https://doi.org/10.1016/j.cose.2026.104909)
