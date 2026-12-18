"""Freeze everything the web platform needs for the zero-day section (main split exe_vrw, seed 0).

  1. TF-IDF + LinearSVM refitted on the seed-0 training split with the settings of
     run_baselines.py; its val/test scores must match the saved experiment scores.
  2. calibration.json: prototype threshold (from the checkpoint), LinearSVM and ensemble thresholds
     at 1% FPR on validation benign, and the validation-benign mean/std used by the ensemble.
  3. Demo reports: raw JSON files copied unchanged from the RanDS zip into demo_samples/zeroday/,
     chosen by fixed rules from the seed-0 test split (see pick_cases); manifest.csv lists them.
  4. Check: every demo file is scored through the live path (inference.py) and must reproduce the
     saved test logits.

Output: experiments/zeroday/platform/, demo_samples/zeroday/
"""
import json
import sys
import zipfile
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
from config import ZIP_PASSWORD, ZIP_PATH  # noqa: E402
from evaluation import threshold_at_fpr  # noqa: E402

ROOT = HERE.parents[1]
EXP = ROOT / "experiments" / "zeroday"
ZD = ROOT / "data_new" / "zeroday"
OUT = EXP / "platform"
DEMO = ROOT / "demo_samples" / "zeroday"
SPLIT, SEED, RUN = "exe_vrw", 0, "vrw_guide_t64num_k4"
WELL_KNOWN = ["LockBit", "WannaCry", "Conti", "Ryuk", "REvil", "Sodinokibi", "Babuk", "BlackCat", "Hive",
              "Maze", "GandCrab", "Phobos", "Dharma", "Cerber", "Locky", "Petya", "NotPetya", "Clop",
              "DarkSide", "BlackBasta", "Royal", "Akira", "Ragnar", "Medusa", "Makop", "Chaos"]


def fit_baseline():
    split = pd.read_csv(ZD / "splits" / f"{SPLIT}_s{SEED}.csv", keep_default_na=False)
    cache = pd.read_parquet(ROOT / "data_new" / "tokens_cache.parquet")
    tokens = pd.Series(cache.Tokens.fillna("").to_numpy(), index=cache.SHA256.str.lower())
    text = {p: tokens.loc[split[split.split == p].sha256].tolist() for p in ("train", "val", "test")}
    y_train = split[split.split == "train"].label.to_numpy()
    tfidf = TfidfVectorizer(max_features=15000, sublinear_tf=True, token_pattern=r"\S+",
                            lowercase=False, dtype=np.float32)
    x_train = tfidf.fit_transform(text["train"])
    svm = LinearSVC(C=1.0, dual=False, max_iter=2000, random_state=42).fit(x_train, y_train)
    val, test = (svm.decision_function(tfidf.transform(text[p])) for p in ("val", "test"))
    saved = np.load(EXP / "baselines" / f"{SPLIT}_s{SEED}_scores.npz", allow_pickle=True)
    diff = max(np.abs(val - saved["LinearSVM_val"]).max(), np.abs(test - saved["LinearSVM_test"]).max())
    print(f"LinearSVM refit: max |score - saved score| = {diff:.2e}")
    assert diff < 1e-4, "refitted LinearSVM does not reproduce the experiment"
    joblib.dump({"tfidf": tfidf, "svm": svm}, OUT / "tfidf_linearsvm.joblib", compress=3)
    return val, test, saved


def calibrate(svm_val, saved):
    import torch
    ck = torch.load(EXP / "proto" / f"{RUN}_s{SEED}" / "model.pt", weights_only=False)
    p = np.load(EXP / "proto" / f"{RUN}_s{SEED}" / "scores.npz", allow_pickle=True)
    yv = saved["y_val"]
    assert (p["y_val"] == yv).all()
    stats = lambda s: (float(s[yv == 0].mean()), float(s[yv == 0].std() + 1e-9))  # as ensemble.py
    mp, sp = stats(p["val"].astype(float))
    ms, ss = stats(svm_val)
    ens_val = ((p["val"].astype(float) - mp) / sp + (svm_val - ms) / ss) / 2
    cal = {"split": SPLIT, "split_seed": SEED, "run": RUN,
           "proto_checkpoint": f"experiments/zeroday/proto/{RUN}_s{SEED}/model.pt",
           "tokens": 64, "numbers": "num", "target_fpr": 0.01,
           "proto_threshold": float(ck["threshold"]),
           "proto_threshold_recomputed": threshold_at_fpr(p["val"], yv, 0.01),
           "svm_threshold": threshold_at_fpr(svm_val, yv, 0.01),
           "ensemble_threshold": threshold_at_fpr(ens_val, yv, 0.01),
           "proto_val_benign_mean": mp, "proto_val_benign_std": sp,
           "svm_val_benign_mean": ms, "svm_val_benign_std": ss}
    saved_ens = json.loads((EXP / "ensemble" / f"{SPLIT}_{RUN}+LinearSVM_s{SEED}.json").read_text())
    print("saved ensemble threshold:", saved_ens["val"]["threshold"], "| recomputed:", cal["ensemble_threshold"])
    assert abs(saved_ens["val"]["threshold"] - cal["ensemble_threshold"]) < 1e-6
    cal["final"] = final_decision_params(cal, p["val"].astype(float), svm_val, yv)
    (OUT / "calibration.json").write_text(json.dumps(cal, indent=1), encoding="utf-8")
    return cal, p


def final_decision_params(cal, proto_val, svm_val, yv):
    """Parameters of the platform's final decision (platform only, not part of the thesis results).

    Each model's score s is mapped to 0-1 with 1 / (1 + exp(-(s - threshold) / scale)): a score at the
    model's threshold gives 0.5. scale = std of the model's scores on the validation benign reports.
    The final score is the weighted mean of the three values; weights are proportional to each model's
    F1 on the validation set (families unseen in training) at its own threshold. Final > 0.5 -> ransomware.
    Only validation data is used, as for the thresholds.
    """
    z = lambda s, m: (s - cal[f"{m}_val_benign_mean"]) / cal[f"{m}_val_benign_std"]
    ens_val = (z(proto_val, "proto") + z(svm_val, "svm")) / 2
    out = {"rule": "final = sum(weight * 1/(1+exp(-(score-threshold)/scale))); ransomware if final > 0.5",
           "weights_from": "validation F1 at each model's threshold", "cutoff": 0.5, "models": {}}
    for name, s, t in (("proto", proto_val, cal["proto_threshold"]), ("svm", svm_val, cal["svm_threshold"]),
                       ("ensemble", ens_val, cal["ensemble_threshold"])):
        pred = s > t
        tp, fp, fn = int((pred & (yv == 1)).sum()), int((pred & (yv == 0)).sum()), int((~pred & (yv == 1)).sum())
        out["models"][name] = {"val_f1": 2 * tp / (2 * tp + fp + fn), "scale": float(s[yv == 0].std() + 1e-9)}
    total = sum(m["val_f1"] for m in out["models"].values())
    for m in out["models"].values():
        m["weight"] = m["val_f1"] / total
    return out


def add_final_only():
    """Add the final-decision parameters to the existing calibration.json without refitting anything."""
    cal = json.loads((OUT / "calibration.json").read_text(encoding="utf-8"))
    saved = np.load(EXP / "baselines" / f"{SPLIT}_s{SEED}_scores.npz", allow_pickle=True)
    p = np.load(EXP / "proto" / f"{RUN}_s{SEED}" / "scores.npz", allow_pickle=True)
    yv = saved["y_val"]
    assert (p["y_val"] == yv).all()
    cal["final"] = final_decision_params(cal, p["val"].astype(float), saved["LinearSVM_val"].astype(float), yv)
    (OUT / "calibration.json").write_text(json.dumps(cal, indent=1), encoding="utf-8")
    print(json.dumps(cal["final"], indent=1))


def pick_cases(cal, p, svm_test, saved):
    """Fixed rules on the seed-0 test split; no case is chosen by looking at the live output."""
    x = np.load(EXP / "xai" / RUN / f"s{SEED}_per_report.npz", allow_pickle=True)
    assert (x["y"] == saved["y_test"]).all() and np.allclose(x["base"], p["test"], atol=1e-3)
    y, fam, sha, base = x["y"], x["family"].astype(str), x["sha256"].astype(str), x["base"]
    z_p = (base - cal["proto_val_benign_mean"]) / cal["proto_val_benign_std"]
    z_s = (svm_test - cal["svm_val_benign_mean"]) / cal["svm_val_benign_std"]
    ens = (z_p + z_s) / 2
    pt, st, et = base > cal["proto_threshold"], svm_test > cal["svm_threshold"], ens > cal["ensemble_threshold"]
    drop = np.nan_to_num(x["drop"], nan=-np.inf)
    cases = []

    def add(tag, title, i):
        cases.append({"file": f"{len(cases) + 1}_{tag}.json", "title": title, "sha256": sha[i],
                      "label": int(y[i]), "family": fam[i], "proto_logit": float(base[i]),
                      "svm_score": float(svm_test[i]), "ensemble_score": float(ens[i]),
                      "proto_decision": bool(pt[i]), "svm_decision": bool(st[i]), "ensemble_decision": bool(et[i])})

    test_fams = set(fam[y == 1])
    known = [f for f in WELL_KNOWN if f in test_fams]
    print("well-known families in the seed-0 test split:", known)
    # 1. well-known family, detected by all three, median logit of its detected reports
    f0 = max(known, key=lambda f: ((fam == f) & pt).sum())
    idx = np.flatnonzero((fam == f0) & pt & st & et)
    add(f"{f0}_unseen_family_detected", f"{f0}: training never saw this family, detected",
        idx[np.argsort(base[idx])[len(idx) // 2]])
    # 2. detected, and hiding the single most important category flips the decision (largest drop)
    flip = (y == 1) & pt & ((base - drop.max(1)) <= cal["proto_threshold"])
    i = np.flatnonzero(flip)[np.argmax(drop.max(1)[flip])]
    add(f"{fam[i]}_decision_rests_on_one_category", f"{fam[i]}: one category carries the decision", i)
    # 3. missed by the prototype model, caught by the ensemble (largest ensemble margin)
    rescue = (y == 1) & ~pt & et & ~np.isin(fam, [c["family"] for c in cases])  # a new family
    i = np.flatnonzero(rescue)[np.argmax(ens[rescue])]
    add(f"{fam[i]}_missed_by_prototype_caught_by_ensemble", f"{fam[i]}: missed by the prototype model, caught by the ensemble", i)
    # 4. missed by all three (closest to the prototype threshold)
    miss = (y == 1) & ~pt & ~st & ~et
    i = np.flatnonzero(miss)[np.argmax(base[miss])]
    add(f"{fam[i]}_missed", f"{fam[i]}: missed by all models", i)
    # 5. benign, highest prototype score (false alarm)
    fp = (y == 0) & pt
    i = np.flatnonzero(fp)[np.argmax(base[fp])]
    add("benign_false_alarm", "Benign software flagged as ransomware (false alarm)", i)
    # 6. benign, correctly passed by all three, median prototype score among those
    tn = np.flatnonzero((y == 0) & ~pt & ~st & ~et)
    add("benign_correct", "Benign software, correctly passed", tn[np.argsort(base[tn])[len(tn) // 2]])
    return pd.DataFrame(cases)


def export_demo(cases):
    DEMO.mkdir(parents=True, exist_ok=True)
    for old in DEMO.glob("*.json"):
        old.unlink()
    with zipfile.ZipFile(ZIP_PATH) as z:
        for r in cases.itertuples():
            (DEMO / r.file).write_bytes(z.read(f"dataset/{r.sha256[:2]}/{r.sha256}.json", pwd=ZIP_PASSWORD))
    cases.to_csv(DEMO / "manifest.csv", index=False)


def check_demo(cases):
    from inference import ZeroDayScorer
    scorer = ZeroDayScorer()
    worst = 0.0
    for r in cases.itertuples():
        res = scorer.score((DEMO / r.file).read_bytes())
        d = max(abs(res["proto"]["logit"] - r.proto_logit), abs(res["svm"]["score"] - r.svm_score),
                abs(res["ensemble"]["score"] - r.ensemble_score))
        worst = max(worst, d)
        info = scorer.lookup(res["content_hash"])
        print(f"{r.file:60s} proto={res['proto']['logit']:7.3f} svm={res['svm']['score']:7.3f} "
              f"ens={res['ensemble']['score']:6.2f} diff={d:.1e} split={info and info['split']} "
              f"in_train={info and info['family_in_training']} {res['timing_ms']['total_ms']:.0f} ms")
    assert worst < 1e-3, "live scores differ from the experiment scores"
    print(f"all demo reports reproduce the experiment scores (max diff {worst:.1e})")


def export_results():
    """Per-seed test metrics of every model (same sources as the thesis tables) and seed-0
    per-family recall of the three models used in the platform -> results.json."""
    sys.path.insert(0, str(ROOT / "src" / "thesis_figures"))
    import results_tables as rt
    keep = ("family_macro_recall", "family_macro_recall_ci", "family_macro_recall_min10", "sample_recall",
            "fpr", "fpr_ci", "auroc", "precision", "f1", "accuracy", "tp", "fp", "tn", "fn", "n_families",
            "families_fully_missed", "n_benign", "n_ransomware", "false_positives")
    out = {}
    for split, prefix, title in (("exe_vrw", "vrw_", "verified"), ("exe_allfam", "", "all_labels")):
        out[title] = [{"group": g, "model": m, "seeds": [{k: r[k] for k in keep if k in r} for r in res]}
                      for g, m, res in rt.collect(split, prefix)]
        for m in out[title]:
            for r in m["seeds"]:
                if "tn" not in r:  # older result files: rebuild the counts from what they store
                    r["fp"] = r.get("fp", r["false_positives"])
                    r["tp"] = r.get("tp", int(round(r["sample_recall"] * r["n_ransomware"])))
                    r["fn"], r["tn"] = r["n_ransomware"] - r["tp"], r["n_benign"] - r["fp"]
    per = {}
    for name, path, key in (("Prototype (family-out)", EXP / "proto" / f"{RUN}_s{SEED}" / "results.json", None),
                            ("TF-IDF Linear SVM", EXP / "baselines" / f"{SPLIT}_s{SEED}.json", "LinearSVM"),
                            ("Ensemble", EXP / "ensemble" / f"{SPLIT}_{RUN}+LinearSVM_s{SEED}.json", None)):
        d = json.loads(path.read_text())
        d = d["models"][key]["calibrated"] if key else d
        per[name] = {r["family"]: [r["samples"], r["detected"]] for r in d["test_per_family"]}
    out["seed0_per_family"] = per
    (OUT / "results.json").write_text(json.dumps(out), encoding="utf-8")
    print("results.json:", {k: len(v) for k, v in out.items()})


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    if "--results-only" in sys.argv:
        export_results()
        return
    if "--final-only" in sys.argv:
        add_final_only()
        return
    export_results()
    svm_val, svm_test, saved = fit_baseline()
    cal, p = calibrate(svm_val, saved)
    print(json.dumps(cal, indent=1))
    cases = pick_cases(cal, p, svm_test, saved)
    export_demo(cases)
    print(cases[["file", "family", "proto_logit", "svm_score", "ensemble_score"]].to_string(index=False))
    check_demo(cases)


if __name__ == "__main__":
    main()
