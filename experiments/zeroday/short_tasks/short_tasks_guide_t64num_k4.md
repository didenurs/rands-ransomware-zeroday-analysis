# Guideline short tasks (family-out = guide_t64num_k4, family-in = guide_t64num_k4_in)

## 1. Two episodes from training families A-E (family-out, seed 0)

| Role | Family | Training samples |
|---|---|---|
| A | Mardom | 386 |
| B | TrickBot | 290 |
| C | Quasar | 290 |
| D | MSILMamut | 286 |
| E | Nanobot | 244 |

- Episode 1: support families A, B, C (12 ransomware + 12 benign), query families D, E (8 ransomware + 8 benign). Overlap: none.
- Episode 2: support families B, C, D (12 ransomware + 12 benign), query families A, E (8 ransomware + 8 benign). Overlap: none.

- Check over 1800 episodes (30 epochs x 60, real settings: 24 support / 8 query families): support-query family overlap 0; validation/test families used 0 of 157; 297 of 297 training families appeared.

## 2. Numerical example (guideline)

- Risk logit = 8 x (0.80 - 0.55) = 2.00 > threshold 1.20 -> ransomware.
- Process category removed: logit 0.90; drop = 1.10; 0.90 <= 1.20 -> the decision changes to benign. The model's decision on this report is sensitive to process telemetry.
- Limit: this shows sensitivity, not cause; that process events alone prove ransomware needs expert review (and in a Transformer removing a category also changes the context of the other categories).

- Real counterpart (test set, seed 0, ConvAgent): logit 3.87; removing loaded_modules gives 0.38 (drop 3.50), below the threshold -> benign.

## 3. Two test families

| Seed | Macro recall out / in | Difference | From families < 10 samples | From families >= 10 samples |
|---|---|---|---|---|
| 0 | 0.897 / 0.895 | +0.002 | +0.004 (37 families) | -0.003 (36 families) |
| 1 | 0.882 / 0.901 | -0.018 | -0.018 (43 families) | +0.000 (29 families) |
| 2 | 0.875 / 0.869 | +0.006 | +0.002 (49 families) | +0.005 (25 families) |

Seed 0, the largest test family and the small family with the largest family-out vs family-in gap:

| Family | Test samples | Coverage (non-empty categories of 16) | Recall family-out | Recall family-in | Recall LinearSVM |
|---|---|---|---|---|---|
| LockBit | 1747 | 13.7 | 0.949 | 0.949 | 0.984 |
| Chameleon | 2 | 15.0 | 1.000 | 0.500 | 0.500 |

Weight in family-macro recall: each of the 73 test families counts 1/73; LockBit (1747 samples) and Chameleon (2 samples) weigh the same, so a single missed sample of Chameleon moves macro recall by 0.0068.
