# XAI case studies (guide_t64num_k4, seed 0, threshold 2.831)

## TP typical (LockBit)
family=LockBit  sha256=1f724ffd9933fc34...  logit=8.990  decision=ransomware

| category | events | logit after removal | drop | flips | sim ransomware | sim benign |
|---|---|---|---|---|---|---|
| loaded_modules | 9 | 8.58 | 0.41 |  | 0.96 | 0.32 |
| processes_tree | 15 | 8.77 | 0.22 |  | 0.98 | -0.32 |
| network_dns_lookups | 15 | 8.78 | 0.21 |  | 0.95 | -0.08 |
| created_files | 3 | 8.79 | 0.20 |  | 0.93 | -0.14 |
| killed_process | 6 | 8.80 | 0.19 |  | 0.98 | -0.29 |
| accessed_mutexes | 1 | 8.82 | 0.17 |  | 0.96 | -0.24 |
| changed_files | 1 | 8.85 | 0.14 |  | 0.91 | -0.10 |
| deleted_files | 4 | 8.88 | 0.11 |  | 0.96 | 0.13 |
| created_process | 4 | 8.97 | 0.02 |  | 0.98 | 0.09 |
| created_registry_keys | 12 | 9.03 | -0.04 |  | 0.98 | 0.01 |
| accessed_registry_keys | 9 | 9.06 | -0.07 |  | 0.87 | 0.39 |
| accessed_files | 9 | 9.08 | -0.09 |  | 0.86 | 0.29 |
| executed_commands | 1 | 9.20 | -0.21 |  | 0.73 | 0.29 |
| network_traffic_ips | 3 | 9.25 | -0.25 |  | 0.98 | 0.63 |
| created_mutexes | 1 | 9.68 | -0.69 |  | 0.12 | 0.46 |
| critical_api_calls | 0 | not observed | | | 0.93 | 0.08 |

## TP, flips when top category removed
family=ConvAgent  sha256=05886d06ae1ab543...  logit=3.873  decision=ransomware

| category | events | logit after removal | drop | flips | sim ransomware | sim benign |
|---|---|---|---|---|---|---|
| loaded_modules | 1 | 0.38 | 3.50 | yes | 0.83 | 0.25 |
| executed_commands | 3 | 2.08 | 1.80 | yes | 0.87 | 0.16 |
| created_process | 4 | 2.60 | 1.27 | yes | 0.90 | 0.19 |
| accessed_registry_keys | 88 | 2.89 | 0.98 |  | 0.96 | 0.87 |
| accessed_files | 91 | 2.98 | 0.89 |  | 0.92 | 0.81 |
| network_traffic_ips | 3 | 3.69 | 0.18 |  | 0.89 | 0.70 |
| network_dns_lookups | 2 | 3.93 | -0.06 |  | 0.78 | 0.14 |
| created_files | 2 | 4.01 | -0.13 |  | 0.85 | 0.20 |
| critical_api_calls | 2 | 4.67 | -0.79 |  | 0.63 | 0.52 |
| deleted_files | 7 | 4.76 | -0.89 |  | 0.86 | 0.55 |
| killed_process | 5 | 5.45 | -1.58 |  | 0.85 | 0.73 |
| processes_tree | 6 | 6.41 | -2.53 |  | 0.88 | 0.73 |
| created_registry_keys | 0 | not observed | | | 0.79 | 0.79 |
| changed_files | 0 | not observed | | | 0.97 | 0.71 |
| accessed_mutexes | 0 | not observed | | | 0.91 | 0.56 |
| created_mutexes | 0 | not observed | | | 0.84 | 0.85 |

## FN closest to threshold
family=Enigma  sha256=4a81c4e4b235e6da...  logit=2.821  decision=benign

| category | events | logit after removal | drop | flips | sim ransomware | sim benign |
|---|---|---|---|---|---|---|
| network_dns_lookups | 1 | -0.59 | 3.41 |  | 0.65 | -0.08 |
| loaded_modules | 59 | 0.87 | 1.95 |  | 0.88 | 0.58 |
| accessed_files | 21 | 0.96 | 1.86 |  | 0.90 | 0.43 |
| critical_api_calls | 2 | 1.53 | 1.30 |  | 0.22 | -0.25 |
| created_mutexes | 5 | 2.56 | 0.26 |  | 0.89 | 0.57 |
| processes_tree | 3 | 4.55 | -1.72 | yes | 0.93 | 0.55 |
| created_registry_keys | 16 | 7.86 | -5.04 | yes | 0.71 | 0.65 |
| created_files | 0 | not observed | | | 0.72 | 0.81 |
| network_traffic_ips | 0 | not observed | | | 0.78 | 0.85 |
| accessed_registry_keys | 0 | not observed | | | 0.44 | 0.52 |
| deleted_files | 0 | not observed | | | 0.84 | 0.81 |
| changed_files | 0 | not observed | | | 0.96 | 0.75 |
| accessed_mutexes | 0 | not observed | | | 0.92 | 0.61 |
| killed_process | 0 | not observed | | | 0.69 | 0.65 |
| created_process | 0 | not observed | | | 0.70 | 0.77 |
| executed_commands | 0 | not observed | | | 0.75 | 0.74 |

## FP highest score
family=  sha256=a09401321e0aa766...  logit=7.675  decision=ransomware

| category | events | logit after removal | drop | flips | sim ransomware | sim benign |
|---|---|---|---|---|---|---|
| network_dns_lookups | 17 | 5.87 | 1.80 |  | 0.91 | -0.08 |
| created_registry_keys | 5 | 6.05 | 1.63 |  | 0.91 | -0.13 |
| deleted_files | 48 | 7.05 | 0.63 |  | 0.95 | 0.21 |
| executed_commands | 42 | 7.31 | 0.37 |  | 0.92 | 0.07 |
| created_files | 178 | 7.50 | 0.17 |  | 0.82 | 0.05 |
| loaded_modules | 94 | 7.63 | 0.05 |  | 0.94 | 0.38 |
| accessed_files | 364 | 7.76 | -0.09 |  | 0.93 | 0.48 |
| created_process | 59 | 7.77 | -0.10 |  | 0.89 | 0.17 |
| network_traffic_ips | 39 | 7.93 | -0.26 |  | 0.96 | 0.64 |
| processes_tree | 5 | 8.03 | -0.36 |  | 0.90 | -0.18 |
| created_mutexes | 14 | 8.10 | -0.43 |  | 0.92 | 0.58 |
| killed_process | 12 | 8.13 | -0.46 |  | 0.92 | -0.01 |
| critical_api_calls | 7 | 8.27 | -0.60 |  | 0.78 | 0.14 |
| accessed_registry_keys | 323 | 8.29 | -0.62 |  | 0.94 | 0.71 |
| changed_files | 0 | not observed | | | 0.94 | 0.69 |
| accessed_mutexes | 0 | not observed | | | 0.88 | 0.54 |
