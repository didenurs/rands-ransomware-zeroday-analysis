"""Live scoring of one RanDS behaviour report for the web platform (zero-day section).

The same steps as the offline experiments, applied to one uploaded JSON file:
  1. tokens: src/tokenizer.py (the function that built data_new/tokens_cache.parquet)
  2. model input: build_dataset.encode_one with the guideline setting (64 distinct tokens per
     category, every number -> <num>)
  3. prototype detector (main model, family-out, seed 0 of exe_vrw): logit, frozen threshold
     at 1% FPR on validation benign
  4. category explanation: each observed category hidden in turn (same rule as xai.py: a removal
     is scored only if at least MIN_COMMON categories stay observed), plus per-category cosine
     similarity to the nearest ransomware and nearest benign prototype
  5. TF-IDF + LinearSVM baseline and the score-level ensemble (z-scores on validation benign,
     equal-weight mean, threshold at 1% FPR on validation)
  6. final decision (platform only): the three scores mapped to 0-1 around their thresholds and
     averaged with weights proportional to validation F1; final > 0.5 -> ransomware

All frozen parameters come from experiments/zeroday/platform/ (made by platform_export.py).
"""
import hashlib
import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
from build_dataset import CATEGORIES, encode_one  # noqa: E402
from proto import Detector  # noqa: E402
from tokenizer import extract_tokens_from_json  # noqa: E402

ROOT = HERE.parents[1]
PLATFORM = ROOT / "experiments" / "zeroday" / "platform"
ZD = ROOT / "data_new" / "zeroday"
MIN_COMMON = 2
PREFIX_TO_CATEGORY = {prefix: name for name, prefix in CATEGORIES}


class ZeroDayScorer:
    def __init__(self, folder=PLATFORM, threads=4):
        torch.set_num_threads(threads)
        self.cal = json.loads((folder / "calibration.json").read_text(encoding="utf-8"))
        ck = torch.load(ROOT / self.cal["proto_checkpoint"], weights_only=False)
        a = ck["args"]
        self.categories = list(ck["categories"])
        self.model = Detector(len(self.categories), int(a["width"]), head=a["head"],
                              mask_empty=a.get("mask_empty") == "True")
        self.model.load_state_dict(ck["model"])
        self.model.eval()
        self.bank = ck["bank"]
        self.threshold = float(ck["threshold"])
        baseline = joblib.load(folder / "tfidf_linearsvm.joblib")
        self.tfidf, self.svm = baseline["tfidf"], baseline["svm"]
        self._meta = None

    # ------------------------------------------------------------------ scoring
    @torch.no_grad()
    def score(self, raw: bytes, explain=True):
        t = {}
        t0 = time.perf_counter()
        text = extract_tokens_from_json(raw)
        ids, counts = encode_one(text, self.cal["tokens"], {}, self.cal["numbers"])
        t["parse_ms"] = 1000 * (time.perf_counter() - t0)

        t0 = time.perf_counter()
        ids_t = torch.from_numpy(ids.astype(np.int64))[None]
        counts_t = torch.from_numpy(counts)[None]
        present = counts > 0
        observed = np.flatnonzero(present)
        n_rows = 1 + (len(observed) if explain else 0)
        removed = torch.zeros(n_rows, len(self.categories), dtype=torch.bool)
        for row, j in enumerate(observed if explain else [], start=1):
            removed[row, j] = True
        z, visible = self.model.encode(ids_t.expand(n_rows, -1, -1), counts_t.expand(n_rows, -1), removed)
        logits, details = self.model.logits(z, visible, self.bank)
        logits = logits.numpy()
        base = float(logits[0])
        t["model_ms"] = 1000 * (time.perf_counter() - t0)

        rows = []
        if explain:
            (pair_b, sim_b), (pair_r, sim_r) = details
            near_b, near_r = int(pair_b[0].argmax()), int(pair_r[0].argmax())
            s_b, s_r = sim_b[0, near_b].numpy(), sim_r[0, near_r].numpy()
            enough = len(observed) - 1 >= MIN_COMMON
            drop = {j: base - float(logits[r]) for r, j in enumerate(observed, start=1)}
            for j, name in enumerate(self.categories):
                scored = present[j] and enough
                rows.append({"category": name, "events": int(counts[j]), "observed": bool(present[j]),
                             "drop": drop[j] if scored else np.nan,
                             "logit_after": base - drop[j] if scored else np.nan,
                             "flips": bool(scored and base > self.threshold >= base - drop[j]),
                             "sim_ransomware": float(s_r[j]), "sim_benign": float(s_b[j])})
            proto_info = {"nearest_ransomware": near_r, "nearest_benign": near_b,
                          "pair_ransomware": float(pair_r[0, near_r]), "pair_benign": float(pair_b[0, near_b])}
        else:
            proto_info = {}

        t0 = time.perf_counter()
        svm = float(self.svm.decision_function(self.tfidf.transform([text]))[0])
        c = self.cal
        z_p = (base - c["proto_val_benign_mean"]) / c["proto_val_benign_std"]
        z_s = (svm - c["svm_val_benign_mean"]) / c["svm_val_benign_std"]
        ens = (z_p + z_s) / 2
        final = self.final_decision({"proto": (base, self.threshold), "svm": (svm, c["svm_threshold"]),
                                     "ensemble": (float(ens), c["ensemble_threshold"])})
        t["baseline_ms"] = 1000 * (time.perf_counter() - t0)
        t["total_ms"] = sum(t.values())

        return {"text": text, "ids": ids, "counts": counts,
                "content_hash": hashlib.md5(text.encode("utf-8", "replace")).hexdigest(),
                "proto": {"logit": base, "threshold": self.threshold, "ransomware": base > self.threshold,
                          **proto_info},
                "svm": {"score": svm, "threshold": c["svm_threshold"], "ransomware": svm > c["svm_threshold"]},
                "ensemble": {"score": float(ens), "threshold": c["ensemble_threshold"],
                             "ransomware": bool(ens > c["ensemble_threshold"]), "z_proto": z_p, "z_svm": z_s},
                "final": final, "explanation": pd.DataFrame(rows), "timing_ms": t}

    def final_decision(self, scores):
        """Platform-only final decision: each (score, threshold) is mapped to 0-1 (threshold -> 0.5) and the
        values are averaged with weights proportional to validation F1 (parameters in calibration.json)."""
        f = self.cal["final"]
        parts = []
        for name, (s, thr) in scores.items():
            m = f["models"][name]
            p = float(1 / (1 + np.exp(-(s - thr) / m["scale"])))
            parts.append({"model": name, "score": s, "threshold": thr, "p": p, "val_f1": m["val_f1"],
                          "weight": m["weight"], "contribution": m["weight"] * p})
        score = sum(x["contribution"] for x in parts)
        return {"score": score, "ransomware": score > f["cutoff"], "cutoff": f["cutoff"], "parts": parts}

    # ------------------------------------------------------------------ helpers
    def examples(self, text, per_category=4):
        """A few distinct normalised entries per category, for display."""
        out = {name: [] for name in self.categories}
        for entry in text.split(" ") if text else ():
            prefix, _, value = entry.partition(":")
            name = PREFIX_TO_CATEGORY.get(prefix)
            if name and len(out[name]) < per_category and value not in out[name]:
                out[name].append(value)
        return out

    def lookup(self, content_hash):
        """Where the report sits in the dataset (matched by the hash of its token string, as in
        the leakage checks). Returns None for a report that is not in RanDS."""
        if self._meta is None:
            meta = pd.read_parquet(ZD / "meta.parquet")[["sha256", "label", "family", "year", "content_hash"]]
            split = pd.read_csv(ZD / "splits" / f"{self.cal['split']}_s{self.cal['split_seed']}.csv",
                                keep_default_na=False)[["sha256", "split"]]
            self._meta = meta.merge(split, on="sha256", how="left")
            self._train_families = set(split.merge(meta, on="sha256").query("split == 'train' and label == 1").family)
        hit = self._meta[self._meta.content_hash == content_hash]
        if hit.empty:
            return None
        r = hit.iloc[0]
        return {"sha256": r.sha256, "label": int(r.label), "family": r.family, "year": r.year,
                "split": r.split if isinstance(r.split, str) else "not in this split",
                "family_in_training": bool(r.label == 1 and r.family in self._train_families),
                "duplicates": int(len(hit))}
