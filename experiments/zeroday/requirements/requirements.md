# Requirement measurements

- FR1: 82840 reports x 16 categories x 64 tokens; 82840 with at least one event.

| Split | Family overlap | sha256 overlap | Content overlap | Test families | Test ransomware / benign |
|---|---|---|---|---|---|
| exe_vrw_s0 | 0 | 0 | 0 | 41 | 1448 / 2343 |
| exe_vrw_s1 | 0 | 0 | 0 | 51 | 891 / 2343 |
| exe_vrw_s2 | 0 | 0 | 0 | 54 | 743 / 2343 |
| exe_allfam_s0 | 0 | 0 | 0 | 73 | 6807 / 2343 |
| exe_allfam_s1 | 0 | 0 | 0 | 72 | 7242 / 2343 |
| exe_allfam_s2 | 0 | 0 | 0 | 74 | 7026 / 2343 |

| Run (exe_vrw) | Minutes per seed (s0/s1/s2) | Mean |
|---|---|---|
| vrw_guide_t64num_k4 | 34.7 / 21.6 / 18.1 | 24.8 |
| vrw_guide_t64num_k4_in | 34.8 / 21.8 / 18.1 | 24.9 |
| vrw_guide_t64num_k4_norank | 34.5 / 21.7 / 18.1 | 24.7 |
| vrw_guide_t64num_linear | 22.2 / 20.4 / 15.3 | 19.3 |

- Baselines (seconds, mean over seeds): {'LogisticRegression': 1.3, 'LinearSVM': 4.1, 'XGBoost': 477.1, 'RandomForest': 8.0, 'MLP_SVD': 52.7}; TF-IDF build 80.0 s
- Hardware: {'cpu': '13th Gen Intel Core i7-1355U (from Win32_Processor)', 'ram_gb': 32, 'gpu_used': False, 'os': 'Windows-11-10.0.26300-SP0', 'python': '3.12.0', 'torch': '2.14.1+cpu', 'threads_per_run': 3}
- NFR5 (model part, 200 test reports): score {'median_ms': 2.2, 'p95_ms': 3.4}, score + category explanation {'median_ms': 4.0, 'p95_ms': 6.5}