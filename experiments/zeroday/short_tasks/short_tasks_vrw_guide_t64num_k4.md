# Guideline short tasks (family-out = vrw_guide_t64num_k4, family-in = vrw_guide_t64num_k4_in)

## 1. Two episodes from training families A-E (family-out, seed 0)

| Role | Family | Training samples |
|---|---|---|
| A | Cerber | 148 |
| B | Medusa | 80 |
| C | TeslaCrypt | 61 |
| D | Nitro | 59 |
| E | Hive | 56 |

- Episode 1: support families A, B, C (12 ransomware + 12 benign), query families D, E (8 ransomware + 8 benign). Overlap: none.
- Episode 2: support families B, C, E (12 ransomware + 12 benign), query families A, D (8 ransomware + 8 benign). Overlap: none.

- Check over 1800 episodes (30 epochs x 60, real settings: 24 support / 8 query families): support-query family overlap 0; validation/test families used 0 of 93; 134 of 134 training families appeared.

## 2. Numerical example (guideline)

- Risk logit = 8 x (0.80 - 0.55) = 2.00 > threshold 1.20 -> ransomware.
- Process category removed: logit 0.90; drop = 1.10; 0.90 <= 1.20 -> the decision changes to benign. The model's decision on this report is sensitive to process telemetry.
- Limit: this shows sensitivity, not cause; that process events alone prove ransomware needs expert review (and in a Transformer removing a category also changes the context of the other categories).

- Real counterpart (test set, seed 0, Babuk): logit 3.69; removing deleted_files gives -2.58 (drop 6.27), below the threshold -> benign.

## 3. Two test families

| Seed | Macro recall out / in | Difference | From families < 10 samples | From families >= 10 samples |
|---|---|---|---|---|
| 0 | 0.938 / 0.929 | +0.009 | +0.005 (23 families) | +0.004 (18 families) |
| 1 | 0.837 / 0.849 | -0.012 | -0.018 (35 families) | +0.006 (16 families) |
| 2 | 0.802 / 0.843 | -0.041 | -0.037 (37 families) | -0.004 (17 families) |

Seed 0, the largest test family and the small family with the largest family-out vs family-in gap:

| Family | Test samples | Coverage (non-empty categories of 16) | Recall family-out | Recall family-in | Recall LinearSVM |
|---|---|---|---|---|---|
| Prometheus | 554 | 14.3 | 0.987 | 0.989 | 0.955 |
| Satan | 3 | 13.7 | 1.000 | 0.667 | 0.667 |

Weight in family-macro recall: each of the 41 test families counts 1/41; Prometheus (554 samples) and Satan (3 samples) weigh the same, so a single missed sample of Satan moves macro recall by 0.0081.
