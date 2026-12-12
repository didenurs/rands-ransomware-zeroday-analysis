# XAI case studies (vrw_guide_t64num_k4, seed 0, threshold 2.543)

## TP typical (Prometheus)
family=Prometheus  sha256=0ce4e3acfbb7ad8f...  logit=9.457  decision=ransomware

| category | events | logit after removal | drop | flips | sim ransomware | sim benign |
|---|---|---|---|---|---|---|
| network_dns_lookups | 5 | 8.75 | 0.70 |  | 0.99 | -0.36 |
| created_mutexes | 6 | 8.99 | 0.47 |  | 0.99 | -0.02 |
| network_traffic_ips | 7 | 9.40 | 0.05 |  | 0.99 | 0.16 |
| critical_api_calls | 3 | 9.40 | 0.05 |  | 0.95 | -0.24 |
| executed_commands | 61 | 9.41 | 0.04 |  | 0.90 | 0.52 |
| created_process | 9 | 9.45 | 0.00 |  | 0.99 | 0.36 |
| killed_process | 8 | 9.46 | 0.00 |  | 0.99 | -0.05 |
| created_registry_keys | 49 | 9.50 | -0.04 |  | 0.99 | 0.12 |
| created_files | 95 | 9.53 | -0.07 |  | 0.99 | 0.16 |
| deleted_files | 51 | 9.54 | -0.09 |  | 0.99 | 0.47 |
| processes_tree | 20 | 9.57 | -0.11 |  | 0.99 | 0.32 |
| accessed_registry_keys | 394 | 9.87 | -0.41 |  | 0.99 | 0.85 |
| loaded_modules | 108 | 9.87 | -0.42 |  | 0.97 | 0.67 |
| accessed_files | 207 | 10.02 | -0.56 |  | 1.00 | 0.79 |
| changed_files | 0 | not observed | | | 0.99 | -0.27 |
| accessed_mutexes | 0 | not observed | | | 0.98 | -0.49 |

## TP, flips when top category removed
family=Babuk  sha256=6195f07015a3408f...  logit=3.689  decision=ransomware

| category | events | logit after removal | drop | flips | sim ransomware | sim benign |
|---|---|---|---|---|---|---|
| deleted_files | 99 | -2.58 | 6.27 | yes | 0.69 | 0.58 |
| created_process | 3 | -0.55 | 4.24 | yes | 0.96 | 0.34 |
| created_files | 440 | -0.07 | 3.76 | yes | 0.36 | 0.20 |
| accessed_files | 305 | 0.48 | 3.21 | yes | 0.83 | 0.85 |
| accessed_registry_keys | 203 | 3.32 | 0.36 |  | 0.85 | 0.94 |
| created_registry_keys | 1 | 3.50 | 0.19 |  | 0.95 | -0.16 |
| created_mutexes | 4 | 3.72 | -0.03 |  | 0.93 | 0.06 |
| executed_commands | 1 | 3.86 | -0.17 |  | 0.74 | 0.60 |
| killed_process | 3 | 4.77 | -1.08 |  | 0.91 | 0.41 |
| accessed_mutexes | 1 | 4.97 | -1.28 |  | 0.56 | 0.48 |
| processes_tree | 5 | 6.80 | -3.11 |  | 0.88 | 0.66 |
| loaded_modules | 10 | 9.16 | -5.47 |  | 0.16 | 0.84 |
| network_dns_lookups | 0 | not observed | | | 0.68 | 0.62 |
| network_traffic_ips | 0 | not observed | | | 0.53 | 0.66 |
| changed_files | 0 | not observed | | | 0.87 | 0.38 |
| critical_api_calls | 0 | not observed | | | 0.59 | 0.69 |

## FN closest to threshold
family=CryptoJoker  sha256=f84e5e9ee5aab878...  logit=2.496  decision=benign

| category | events | logit after removal | drop | flips | sim ransomware | sim benign |
|---|---|---|---|---|---|---|
| processes_tree | 14 | 0.35 | 2.15 |  | 0.86 | 0.66 |
| critical_api_calls | 4 | 0.44 | 2.06 |  | 0.89 | -0.22 |
| loaded_modules | 39 | 0.61 | 1.89 |  | 0.79 | 0.87 |
| network_traffic_ips | 8 | 1.04 | 1.46 |  | 0.93 | 0.33 |
| created_files | 2 | 1.90 | 0.60 |  | 0.94 | 0.05 |
| created_process | 3 | 2.07 | 0.43 |  | 0.95 | 0.69 |
| accessed_files | 160 | 2.13 | 0.36 |  | 0.82 | 0.91 |
| executed_commands | 7 | 2.47 | 0.03 |  | 0.85 | 0.81 |
| created_registry_keys | 14 | 2.67 | -0.18 | yes | 0.79 | 0.46 |
| accessed_registry_keys | 261 | 3.09 | -0.60 | yes | 0.83 | 0.94 |
| deleted_files | 7 | 4.00 | -1.50 | yes | 0.86 | 0.73 |
| network_dns_lookups | 2 | 4.05 | -1.55 | yes | 0.73 | 0.49 |
| killed_process | 14 | 4.59 | -2.09 | yes | 0.62 | 0.74 |
| changed_files | 0 | not observed | | | 0.34 | 0.91 |
| accessed_mutexes | 0 | not observed | | | 0.26 | 0.85 |
| created_mutexes | 0 | not observed | | | 0.18 | 0.87 |

## FP highest score
family=  sha256=9ec905c9f99db52a...  logit=9.892  decision=ransomware

| category | events | logit after removal | drop | flips | sim ransomware | sim benign |
|---|---|---|---|---|---|---|
| network_dns_lookups | 2 | -5.70 | 15.60 | yes | 0.93 | -0.11 |
| killed_process | 1 | 9.85 | 0.04 |  | 0.98 | 0.02 |
| processes_tree | 3 | 10.08 | -0.19 |  | 0.99 | 0.28 |
| loaded_modules | 2 | 10.09 | -0.20 |  | 0.98 | 0.37 |
| created_process | 1 | 10.10 | -0.21 |  | 0.99 | 0.47 |
| accessed_files | 6 | 10.10 | -0.21 |  | 0.96 | 0.33 |
| accessed_registry_keys | 8 | 10.10 | -0.21 |  | 0.95 | 0.44 |
| executed_commands | 1 | 10.13 | -0.24 |  | 0.99 | 0.51 |
| network_traffic_ips | 0 | not observed | | | 0.97 | 0.12 |
| created_registry_keys | 0 | not observed | | | 0.98 | -0.09 |
| deleted_files | 0 | not observed | | | 0.98 | 0.30 |
| changed_files | 0 | not observed | | | 0.97 | -0.24 |
| created_files | 0 | not observed | | | 0.98 | -0.07 |
| accessed_mutexes | 0 | not observed | | | 0.91 | -0.44 |
| created_mutexes | 0 | not observed | | | 0.98 | 0.19 |
| critical_api_calls | 0 | not observed | | | 0.97 | -0.20 |
