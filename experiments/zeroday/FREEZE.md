# Experiment freeze (2026-12-04)

No experiment is re-run after this point. Every number in the thesis tables and the platform comes from
the files below; `python src/zeroday/freeze_manifest.py --check` reports any that changed.

## Data selection and splits (10 files)

- `data_new/zeroday/verified_families.csv` `391d2b4a36ab`
- `data_new/zeroday/family_verification.csv` `0434d34b9858`
- `data_new/zeroday/sources/misp_galaxy_ransomware_2026-12-02.json` `b7e2735b9c8d`
- `data_new/zeroday/sources/malpedia_families_2026-12-02.json` `0829c60def13`
- `data_new/zeroday/splits/exe_vrw_s0.csv` `73b7a148a2b0`
- `data_new/zeroday/splits/exe_vrw_s1.csv` `ef7a59be475b`
- `data_new/zeroday/splits/exe_vrw_s2.csv` `11e4b9334c7c`
- `data_new/zeroday/splits/exe_allfam_s0.csv` `eafc5a457ce0`
- `data_new/zeroday/splits/exe_allfam_s1.csv` `43cf4c882efb`
- `data_new/zeroday/splits/exe_allfam_s2.csv` `23ae86d74201`

## TF-IDF baselines (12 files)

- `experiments/zeroday/baselines/exe_vrw_s0.json` `edae9d337aa9`
- `experiments/zeroday/baselines/exe_vrw_s0_scores.npz` `f18e37461d94`
- `experiments/zeroday/baselines/exe_vrw_s1.json` `6f9b7a62719a`
- `experiments/zeroday/baselines/exe_vrw_s1_scores.npz` `14d6cc572725`
- `experiments/zeroday/baselines/exe_vrw_s2.json` `061b592517ea`
- `experiments/zeroday/baselines/exe_vrw_s2_scores.npz` `74c5b316fe88`
- `experiments/zeroday/baselines/exe_allfam_s0.json` `54c7f711ba43`
- `experiments/zeroday/baselines/exe_allfam_s0_scores.npz` `fa51249b3608`
- `experiments/zeroday/baselines/exe_allfam_s1.json` `9a92054b3261`
- `experiments/zeroday/baselines/exe_allfam_s1_scores.npz` `f526037206ab`
- `experiments/zeroday/baselines/exe_allfam_s2.json` `357b6b400dc2`
- `experiments/zeroday/baselines/exe_allfam_s2_scores.npz` `7857d10282f5`

## Deep models (81 files)

- `experiments/zeroday/proto/vrw_guide_t64num_k4_s0/model.pt` `25ec7d104c8c`
- `experiments/zeroday/proto/vrw_guide_t64num_k4_s0/results.json` `560b9c7e8bcb`
- `experiments/zeroday/proto/vrw_guide_t64num_k4_s0/scores.npz` `5aef891b044e`
- `experiments/zeroday/proto/vrw_guide_t64num_k4_s1/model.pt` `ae636d3ad2fd`
- `experiments/zeroday/proto/vrw_guide_t64num_k4_s1/results.json` `af4729cd4f6e`
- `experiments/zeroday/proto/vrw_guide_t64num_k4_s1/scores.npz` `fbbd0c233b17`
- `experiments/zeroday/proto/vrw_guide_t64num_k4_s2/model.pt` `0b943253b68e`
- `experiments/zeroday/proto/vrw_guide_t64num_k4_s2/results.json` `20f0ee4b9cfa`
- `experiments/zeroday/proto/vrw_guide_t64num_k4_s2/scores.npz` `75d32a41f5bc`
- `experiments/zeroday/proto/vrw_guide_t64num_k4_in_s0/model.pt` `c359e644e4e8`
- `experiments/zeroday/proto/vrw_guide_t64num_k4_in_s0/results.json` `0edc05c255a1`
- `experiments/zeroday/proto/vrw_guide_t64num_k4_in_s0/scores.npz` `c2e5a26d7c10`
- `experiments/zeroday/proto/vrw_guide_t64num_k4_in_s1/model.pt` `6c935d13997d`
- `experiments/zeroday/proto/vrw_guide_t64num_k4_in_s1/results.json` `04e514198301`
- `experiments/zeroday/proto/vrw_guide_t64num_k4_in_s1/scores.npz` `73b68518b448`
- `experiments/zeroday/proto/vrw_guide_t64num_k4_in_s2/model.pt` `dd92c2d302fb`
- `experiments/zeroday/proto/vrw_guide_t64num_k4_in_s2/results.json` `979a82bbb21d`
- `experiments/zeroday/proto/vrw_guide_t64num_k4_in_s2/scores.npz` `cd752d8950a9`
- `experiments/zeroday/proto/vrw_guide_t64num_k4_norank_s0/model.pt` `bd2ef7f60a0f`
- `experiments/zeroday/proto/vrw_guide_t64num_k4_norank_s0/results.json` `2a1da8559f20`
- `experiments/zeroday/proto/vrw_guide_t64num_k4_norank_s0/scores.npz` `bf17fa538dcb`
- `experiments/zeroday/proto/vrw_guide_t64num_k4_norank_s1/model.pt` `bca061aaac96`
- `experiments/zeroday/proto/vrw_guide_t64num_k4_norank_s1/results.json` `aea6bc7d2438`
- `experiments/zeroday/proto/vrw_guide_t64num_k4_norank_s1/scores.npz` `59778665f3e1`
- `experiments/zeroday/proto/vrw_guide_t64num_k4_norank_s2/model.pt` `d90d57bc6ff1`
- `experiments/zeroday/proto/vrw_guide_t64num_k4_norank_s2/results.json` `3bda53f1d420`
- `experiments/zeroday/proto/vrw_guide_t64num_k4_norank_s2/scores.npz` `38608cf791c1`
- `experiments/zeroday/proto/vrw_guide_t64num_linear_s0/model.pt` `245b33d7405c`
- `experiments/zeroday/proto/vrw_guide_t64num_linear_s0/results.json` `79daa3a980b2`
- `experiments/zeroday/proto/vrw_guide_t64num_linear_s0/scores.npz` `c1eb727127e8`
- `experiments/zeroday/proto/vrw_guide_t64num_linear_s1/model.pt` `bad8a23aa339`
- `experiments/zeroday/proto/vrw_guide_t64num_linear_s1/results.json` `36d4ed5333c8`
- `experiments/zeroday/proto/vrw_guide_t64num_linear_s1/scores.npz` `2bd923cea87d`
- `experiments/zeroday/proto/vrw_guide_t64num_linear_s2/model.pt` `8d20b3dd41d2`
- `experiments/zeroday/proto/vrw_guide_t64num_linear_s2/results.json` `767e0234fa85`
- `experiments/zeroday/proto/vrw_guide_t64num_linear_s2/scores.npz` `0f7f890e4ed5`
- `experiments/zeroday/proto/guide_t64num_k4_s0/model.pt` `63e36f4a3e3b`
- `experiments/zeroday/proto/guide_t64num_k4_s0/results.json` `fcf6075128fb`
- `experiments/zeroday/proto/guide_t64num_k4_s0/scores.npz` `e2a623909b8e`
- `experiments/zeroday/proto/guide_t64num_k4_s1/model.pt` `60c53bbf593f`
- `experiments/zeroday/proto/guide_t64num_k4_s1/results.json` `99a17996e8d4`
- `experiments/zeroday/proto/guide_t64num_k4_s1/scores.npz` `882a9f82f85a`
- `experiments/zeroday/proto/guide_t64num_k4_s2/model.pt` `df470846be63`
- `experiments/zeroday/proto/guide_t64num_k4_s2/results.json` `fb050b967da3`
- `experiments/zeroday/proto/guide_t64num_k4_s2/scores.npz` `5cc72d81e7e7`
- `experiments/zeroday/proto/guide_t64num_k4_in_s0/model.pt` `0a37aedbdc96`
- `experiments/zeroday/proto/guide_t64num_k4_in_s0/results.json` `cb5fdfab10a4`
- `experiments/zeroday/proto/guide_t64num_k4_in_s0/scores.npz` `e0434dc74265`
- `experiments/zeroday/proto/guide_t64num_k4_in_s1/model.pt` `356f1512d8dc`
- `experiments/zeroday/proto/guide_t64num_k4_in_s1/results.json` `93426fbf543d`
- `experiments/zeroday/proto/guide_t64num_k4_in_s1/scores.npz` `72b4176d2eb7`
- `experiments/zeroday/proto/guide_t64num_k4_in_s2/model.pt` `62dd8edea6fc`
- `experiments/zeroday/proto/guide_t64num_k4_in_s2/results.json` `ee221d2e592a`
- `experiments/zeroday/proto/guide_t64num_k4_in_s2/scores.npz` `b91c61f4fdaa`
- `experiments/zeroday/proto/guide_t64num_k4_norank_s0/model.pt` `553bedb62b1f`
- `experiments/zeroday/proto/guide_t64num_k4_norank_s0/results.json` `d0cc385c5f6b`
- `experiments/zeroday/proto/guide_t64num_k4_norank_s0/scores.npz` `3e001dad1438`
- `experiments/zeroday/proto/guide_t64num_k4_norank_s1/model.pt` `09adac6dcb6b`
- `experiments/zeroday/proto/guide_t64num_k4_norank_s1/results.json` `1c88d24d4966`
- `experiments/zeroday/proto/guide_t64num_k4_norank_s1/scores.npz` `7c93f6381ee8`
- `experiments/zeroday/proto/guide_t64num_k4_norank_s2/model.pt` `cf8786e67f4b`
- `experiments/zeroday/proto/guide_t64num_k4_norank_s2/results.json` `4294de8501ba`
- `experiments/zeroday/proto/guide_t64num_k4_norank_s2/scores.npz` `c25a4e6bc591`
- `experiments/zeroday/proto/guide_t64num_linear_s0/model.pt` `6f5eb625d216`
- `experiments/zeroday/proto/guide_t64num_linear_s0/results.json` `4d12b5e4cdba`
- `experiments/zeroday/proto/guide_t64num_linear_s0/scores.npz` `19b796752daa`
- `experiments/zeroday/proto/guide_t64num_linear_s1/model.pt` `32b71ea01ff7`
- `experiments/zeroday/proto/guide_t64num_linear_s1/results.json` `754ce0b1adbf`
- `experiments/zeroday/proto/guide_t64num_linear_s1/scores.npz` `cc0064907546`
- `experiments/zeroday/proto/guide_t64num_linear_s2/model.pt` `483b3c2f8693`
- `experiments/zeroday/proto/guide_t64num_linear_s2/results.json` `3d9e4f9e9e1e`
- `experiments/zeroday/proto/guide_t64num_linear_s2/scores.npz` `4aedb98796ac`
- `experiments/zeroday/proto/guide_t64num_k4_mask_s0/model.pt` `1fa0b7699a2e`
- `experiments/zeroday/proto/guide_t64num_k4_mask_s0/results.json` `983b3d6dce75`
- `experiments/zeroday/proto/guide_t64num_k4_mask_s0/scores.npz` `7fc29dc8e276`
- `experiments/zeroday/proto/guide_t64num_k4_mask_s1/model.pt` `a4c6aa6d91cc`
- `experiments/zeroday/proto/guide_t64num_k4_mask_s1/results.json` `5bf7b7d773b0`
- `experiments/zeroday/proto/guide_t64num_k4_mask_s1/scores.npz` `32a915ca2377`
- `experiments/zeroday/proto/guide_t64num_k4_mask_s2/model.pt` `7bc4f3580eef`
- `experiments/zeroday/proto/guide_t64num_k4_mask_s2/results.json` `39fe67ef0e29`
- `experiments/zeroday/proto/guide_t64num_k4_mask_s2/scores.npz` `a72d748038ab`

## Ensembles and checks (35 files)

- `experiments/zeroday/ensemble/exe_vrw_r4_sensitivity.csv` `efb08c9b5660`
- `experiments/zeroday/ensemble/exe_vrw_runs.csv` `437042addae5`
- `experiments/zeroday/ensemble/exe_vrw_summary.csv` `1f2c324bf6ab`
- `experiments/zeroday/ensemble/exe_vrw_vrw_guide_t64num_k4+LinearSVM_s0.json` `77c23d8a9a87`
- `experiments/zeroday/ensemble/exe_vrw_vrw_guide_t64num_k4+LinearSVM_s1.json` `4c66a5395af9`
- `experiments/zeroday/ensemble/exe_vrw_vrw_guide_t64num_k4+LinearSVM_s2.json` `75c95dd5301c`
- `experiments/zeroday/ensemble/exe_vrw_vrw_guide_t64num_k4_norank+LinearSVM_s0.json` `bb424a3ba353`
- `experiments/zeroday/ensemble/exe_vrw_vrw_guide_t64num_k4_norank+LinearSVM_s1.json` `9a63e17109ef`
- `experiments/zeroday/ensemble/exe_vrw_vrw_guide_t64num_k4_norank+LinearSVM_s2.json` `847ad1393c38`
- `experiments/zeroday/ensemble/exe_vrw_vrw_guide_t64num_linear+LinearSVM_s0.json` `9e724b07fc1b`
- `experiments/zeroday/ensemble/exe_vrw_vrw_guide_t64num_linear+LinearSVM_s1.json` `285d759f9924`
- `experiments/zeroday/ensemble/exe_vrw_vrw_guide_t64num_linear+LinearSVM_s2.json` `eb1f513a25dc`
- `experiments/zeroday/ensemble/exe_allfam_guide_t64num_k4+LinearSVM_s0.json` `b917359e4c3b`
- `experiments/zeroday/ensemble/exe_allfam_guide_t64num_k4+LinearSVM_s1.json` `854cf953839b`
- `experiments/zeroday/ensemble/exe_allfam_guide_t64num_k4+LinearSVM_s2.json` `35329016475f`
- `experiments/zeroday/ensemble/exe_allfam_guide_t64num_k4_mask+LinearSVM_s0.json` `e868750fc9ee`
- `experiments/zeroday/ensemble/exe_allfam_guide_t64num_k4_mask+LinearSVM_s1.json` `71e232bcb0d3`
- `experiments/zeroday/ensemble/exe_allfam_guide_t64num_k4_mask+LinearSVM_s2.json` `0f425d374ac0`
- `experiments/zeroday/ensemble/exe_allfam_guide_t64num_k4_norank+LinearSVM_s0.json` `85c140fdae40`
- `experiments/zeroday/ensemble/exe_allfam_guide_t64num_k4_norank+LinearSVM_s1.json` `e376b9110f9e`
- `experiments/zeroday/ensemble/exe_allfam_guide_t64num_k4_norank+LinearSVM_s2.json` `9c31167ac904`
- `experiments/zeroday/ensemble/exe_allfam_guide_t64num_linear+LinearSVM_s0.json` `8c756903e18e`
- `experiments/zeroday/ensemble/exe_allfam_guide_t64num_linear+LinearSVM_s1.json` `b3acb64953b8`
- `experiments/zeroday/ensemble/exe_allfam_guide_t64num_linear+LinearSVM_s2.json` `cd5b0ae0a166`
- `experiments/zeroday/confusion/exe_allfam_runs.csv` `3f93312c357b`
- `experiments/zeroday/confusion/exe_allfam_summary.csv` `a7c9f6ecf861`
- `experiments/zeroday/confusion/exe_vrw_runs.csv` `b3dba6d47267`
- `experiments/zeroday/confusion/exe_vrw_summary.csv` `43cc7eaf8c92`
- `experiments/zeroday/telemetry/exe_allfam_coverage.csv` `8fe4a6f4a28a`
- `experiments/zeroday/telemetry/exe_allfam_shortcut_runs.csv` `5e91738b466d`
- `experiments/zeroday/telemetry/exe_allfam_shortcut_summary.csv` `f2a2522c196b`
- `experiments/zeroday/telemetry/exe_vrw_coverage.csv` `bcb6f7e63597`
- `experiments/zeroday/telemetry/exe_vrw_shortcut_runs.csv` `12f998a08065`
- `experiments/zeroday/telemetry/exe_vrw_shortcut_summary.csv` `642dc18080f5`
- `experiments/zeroday/telemetry/fill_rate.csv` `129391e1babb`

## XAI (11 files)

- `experiments/zeroday/xai/vrw_guide_t64num_k4/cases_s0.csv` `a5aee94356dd`
- `experiments/zeroday/xai/vrw_guide_t64num_k4/cases_s0.md` `ff8bb69a820c`
- `experiments/zeroday/xai/vrw_guide_t64num_k4/config.json` `63dfc1a8ff87`
- `experiments/zeroday/xai/vrw_guide_t64num_k4/faithfulness_runs.csv` `3395f0d6d6e3`
- `experiments/zeroday/xai/vrw_guide_t64num_k4/faithfulness_summary.csv` `f24e3febc986`
- `experiments/zeroday/xai/vrw_guide_t64num_k4/importance_runs.csv` `db3e9da63631`
- `experiments/zeroday/xai/vrw_guide_t64num_k4/importance_summary.csv` `945daf774ee7`
- `experiments/zeroday/xai/vrw_guide_t64num_k4/per_family.csv` `b9207e72acc0`
- `experiments/zeroday/xai/vrw_guide_t64num_k4/s0_per_report.npz` `d0c75eff6a0f`
- `experiments/zeroday/xai/vrw_guide_t64num_k4/s1_per_report.npz` `e60b8e060647`
- `experiments/zeroday/xai/vrw_guide_t64num_k4/s2_per_report.npz` `ca8aed03eee2`

## Requirements (4 files)

- `experiments/zeroday/requirements/nfr5_end_to_end.json` `b3a6bb5ccf41`
- `experiments/zeroday/requirements/nfr5_end_to_end.md` `659e83a31570`
- `experiments/zeroday/requirements/requirements.json` `9a2a170206cc`
- `experiments/zeroday/requirements/requirements.md` `de3d2ed210a5`

## Platform (10 files)

- `experiments/zeroday/platform/calibration.json` `cbfe3adf5dc8`
- `experiments/zeroday/platform/results.json` `80593af95cd7`
- `experiments/zeroday/platform/tfidf_linearsvm.joblib` `525de64c8759`
- `demo_samples/zeroday/1_Babuk_unseen_family_detected.json` `876bc4093213`
- `demo_samples/zeroday/2_Cryak_decision_rests_on_one_category.json` `f517adadd5cc`
- `demo_samples/zeroday/3_Prometheus_missed_by_prototype_caught_by_ensemble.json` `ddf8fe16cb73`
- `demo_samples/zeroday/4_Xorist_missed.json` `74ece193b97b`
- `demo_samples/zeroday/5_benign_false_alarm.json` `d45adab561ca`
- `demo_samples/zeroday/6_benign_correct.json` `b5fe2ece5f8e`
- `demo_samples/zeroday/manifest.csv` `c4e8ce60a345`
