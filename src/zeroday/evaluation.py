"""Shared evaluation for the zero-day experiments. Every model (baselines and deep models)
is scored with exactly these functions.

Protocol
  1. The decision threshold is chosen on the *validation* benign scores so that at most
     `target_fpr` of them score above it (prediction = score > threshold).
  2. The threshold is frozen and applied to the test split.
  3. Main metric: family-macro recall on test (every held-out family weighs equally).
     Also reported: macro recall over families with >= `min_family` samples, sample-level
     recall (TPR), realised test FPR, precision, F1, AUROC, AUPRC, and the "oracle" TPR at
     the target FPR measured on test itself (ranking quality, independent of threshold
     transfer from val to test).
  4. 95% bootstrap confidence intervals: families are resampled as clusters for recall
     metrics; the benign count is resampled (binomial) for FPR.

Scores must be monotone in "ransomware-ness" (logits, margins or probabilities). Prefer
logits/margins: saturated probabilities create ties at the threshold.
"""
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


def threshold_at_fpr(scores, y, target_fpr=0.01):
    """Smallest threshold such that at most floor(target_fpr * n_benign) benign scores exceed it."""
    benign = np.sort(np.asarray(scores, float)[np.asarray(y) == 0])[::-1]
    if benign.size == 0:
        raise ValueError("No benign samples to set the threshold")
    k = min(int(np.floor(target_fpr * benign.size)), benign.size - 1)
    return float(benign[k])


def _ci(values):
    lo, hi = np.percentile(values, [2.5, 97.5])
    return [round(float(lo), 4), round(float(hi), 4)]


def evaluate(y, scores, family, threshold, target_fpr=0.01, min_family=10,
             n_boot=1000, seed=0):
    y = np.asarray(y).astype(int)
    scores = np.asarray(scores, float)
    family = np.asarray(family).astype(str)
    pred = scores > threshold
    pos, neg = y == 1, y == 0

    names, inverse = np.unique(family[pos], return_inverse=True)
    n_fam = np.bincount(inverse).astype(float)
    tp_fam = np.bincount(inverse, weights=pred[pos]).astype(float)
    rec_fam = tp_fam / n_fam
    big = n_fam >= min_family

    n_benign, fp = int(neg.sum()), int(pred[neg].sum())
    tp = int(pred[pos].sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / int(pos.sum())
    oracle_thr = threshold_at_fpr(scores, y, target_fpr)

    rng = np.random.default_rng(seed)
    idx = rng.integers(len(names), size=(n_boot, len(names)))
    boot_macro = rec_fam[idx].mean(1)
    boot_recall = tp_fam[idx].sum(1) / n_fam[idx].sum(1)
    big_idx = np.flatnonzero(big)
    boot_macro_big = (rec_fam[big_idx][rng.integers(big_idx.size, size=(n_boot, big_idx.size))].mean(1)
                      if big_idx.size else np.full(n_boot, np.nan))
    boot_fpr = rng.binomial(n_benign, fp / n_benign, n_boot) / n_benign

    summary = {
        "threshold": float(threshold),
        "family_macro_recall": float(rec_fam.mean()),
        "family_macro_recall_ci": _ci(boot_macro),
        f"family_macro_recall_min{min_family}": float(rec_fam[big].mean()) if big.any() else None,
        f"family_macro_recall_min{min_family}_ci": _ci(boot_macro_big) if big.any() else None,
        "sample_recall": recall,
        "sample_recall_ci": _ci(boot_recall),
        "fpr": fp / n_benign,
        "fpr_ci": _ci(boot_fpr),
        "false_positives": fp,
        # confusion matrix and accuracy (requested in the original task description)
        "tp": tp, "fp": fp, "tn": n_benign - fp, "fn": int(pos.sum()) - tp,
        "accuracy": (tp + n_benign - fp) / len(y),
        "precision": precision,
        "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
        "auroc": float(roc_auc_score(y, scores)),
        "auprc": float(average_precision_score(y, scores)),
        "oracle_recall_at_target_fpr": float((scores[pos] > oracle_thr).mean()),
        "n_ransomware": int(pos.sum()), "n_benign": n_benign,
        "n_families": int(len(names)), f"n_families_min{min_family}": int(big.sum()),
        "families_fully_missed": int((tp_fam == 0).sum()),
    }
    per_family = [{"family": str(f), "samples": int(n), "detected": int(t), "recall": float(r)}
                  for f, n, t, r in sorted(zip(names, n_fam, tp_fam, rec_fam), key=lambda x: -x[1])]
    return summary, per_family


def run_protocol(val, test, target_fpr=0.01, min_family=10, seed=0):
    """val/test: dicts with "y", "scores", "family". Returns test metrics at the threshold
    chosen on val, plus val metrics at the same threshold."""
    threshold = threshold_at_fpr(val["scores"], val["y"], target_fpr)
    test_summary, per_family = evaluate(test["y"], test["scores"], test["family"], threshold,
                                        target_fpr, min_family, seed=seed)
    val_summary, _ = evaluate(val["y"], val["scores"], val["family"], threshold,
                              target_fpr, min_family, seed=seed)
    return {"target_fpr": target_fpr, "test": test_summary, "val": val_summary,
            "test_per_family": per_family}


if __name__ == "__main__":
    # Sanity check on synthetic scores.
    rng = np.random.default_rng(0)
    yv = np.r_[np.zeros(2000), np.ones(500)]
    sv = np.r_[rng.normal(0, 1, 2000), rng.normal(3, 1, 500)]
    fv = np.r_[[""] * 2000, rng.choice(list("abcde"), 500)]
    thr = threshold_at_fpr(sv, yv, 0.01)
    assert (sv[yv == 0] > thr).mean() <= 0.01
    s, fam = evaluate(yv, sv, fv, thr, min_family=10)
    assert abs(s["fpr"] - 0.0095) < 0.002, s["fpr"]
    assert s["family_macro_recall_ci"][0] <= s["family_macro_recall"] <= s["family_macro_recall_ci"][1]
    ties = np.r_[np.ones(100), np.zeros(900)]  # 10% of benign tied at the top score
    assert (ties > threshold_at_fpr(ties, np.zeros(1000), 0.01)).mean() == 0.0
    print({k: s[k] for k in ("threshold", "fpr", "sample_recall", "family_macro_recall",
                             "family_macro_recall_ci", "oracle_recall_at_target_fpr")})
    print("evaluation sanity checks passed")
