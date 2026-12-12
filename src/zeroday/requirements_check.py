"""Measurements for the requirements in Table 1.1 that are not plain detection metrics.

  FR1   representation built for every RanDS report (shape of the token tensor)
  NFR2  leakage-free splits, recomputed independently of make_splits.py: no ransomware family,
        no sha256 and no report content (content hash) appears in two splits
  NFR3  number of independent split seeds per experiment
  NFR4  hardware / software and training time per run (from the saved training history and logs)
  NFR5  model part of the response time: one report scored on its own (batch size 1), and the
        full category explanation (16 removals + prototype similarities). Parsing an uploaded JSON
        file in the web platform is measured there.

Output: experiments/zeroday/requirements/requirements.json and .md
"""
import json
import platform
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data import load_split  # noqa: E402
from proto import Detector, to_tensors  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
EXP = ROOT / "experiments" / "zeroday"
ZD = ROOT / "data_new" / "zeroday"
OUT = EXP / "requirements"
SPLITS = ("exe_vrw", "exe_allfam")
MAIN_RUNS = ("vrw_guide_t64num_k4", "vrw_guide_t64num_k4_in", "vrw_guide_t64num_k4_norank", "vrw_guide_t64num_linear")


def fr1():
    d = np.load(ZD / "dataset_t64num.npz")
    return {"reports": int(d["ids"].shape[0]), "categories": int(d["ids"].shape[1]),
            "tokens_per_category": int(d["ids"].shape[2]),
            "reports_with_any_event": int((d["counts"].sum(1) > 0).sum())}


def nfr2():
    meta = pd.read_parquet(ZD / "meta.parquet")[["sha256", "content_hash"]]
    out = {}
    for split in SPLITS:
        for seed in (0, 1, 2):
            sp = pd.read_csv(ZD / "splits" / f"{split}_s{seed}.csv", keep_default_na=False).merge(meta, on="sha256")
            parts = {p: sp[sp.split == p] for p in ("train", "val", "test")}
            fam = {p: set(v.family[v.label == 1]) for p, v in parts.items()}
            sha = {p: set(v.sha256) for p, v in parts.items()}
            con = {p: set(v.content_hash) for p, v in parts.items()}
            pairs = (("train", "val"), ("train", "test"), ("val", "test"))
            out[f"{split}_s{seed}"] = {
                "family_overlap": sum(len(fam[a] & fam[b]) for a, b in pairs),
                "sha256_overlap": sum(len(sha[a] & sha[b]) for a, b in pairs),
                "content_overlap": sum(len(con[a] & con[b]) for a, b in pairs),
                "test_families": len(fam["test"]), "test_ransomware": int((parts["test"].label == 1).sum()),
                "test_benign": int((parts["test"].label == 0).sum())}
    return out


def nfr4():
    hw = {"cpu": "13th Gen Intel Core i7-1355U (from Win32_Processor)", "ram_gb": 32, "gpu_used": False,
          "os": platform.platform(), "python": platform.python_version(), "torch": torch.__version__,
          "threads_per_run": 3}
    runs = {}
    for run in MAIN_RUNS:
        mins = []
        for seed in (0, 1, 2):
            h = json.loads((EXP / "proto" / f"{run}_s{seed}" / "results.json").read_text())["history"]
            mins.append(sum(r["train_s"] + r["eval_s"] for r in h) / 60)
        runs[run] = {"minutes_per_seed": [round(m, 1) for m in mins], "mean_minutes": round(float(np.mean(mins)), 1),
                     "epochs": 30, "note": "4 runs in parallel on the same CPU"}
    base = {}
    log = (EXP / "baselines_vrw.log").read_text(encoding="utf-8", errors="replace")
    for m in re.finditer(r"\] (\w+) trained in ([0-9.]+)s", log):
        base.setdefault(m.group(1), []).append(float(m.group(2)))
    tfidf = [float(x) for x in re.findall(r"tfidf \([^)]*\) in ([0-9.]+)s", log)]
    return {"hardware": hw, "deep_runs": runs,
            "baselines_seconds_mean": {k: round(float(np.mean(v)), 1) for k, v in base.items()},
            "tfidf_build_seconds_mean": round(float(np.mean(tfidf)), 1) if tfidf else None}


@torch.no_grad()
def nfr5(n=200):
    torch.set_num_threads(4)
    ck = torch.load(EXP / "proto" / "vrw_guide_t64num_k4_s0" / "model.pt", weights_only=False)
    a = ck["args"]
    parts, cats = load_split(a["split"], int(a["split_seed"]), a["dataset"])
    model = Detector(len(cats), int(a["width"]), head=a["head"])
    model.load_state_dict(ck["model"])
    model.eval()
    bank, test = ck["bank"], parts["test"]
    idx = np.random.default_rng(0).choice(len(test["y"]), n, replace=False)
    score_t, explain_t = [], []
    for i in idx:
        ids, counts = to_tensors(test, np.array([i]), "cpu")
        t0 = time.perf_counter()
        z, vis = model.encode(ids, counts)
        model.logits(z, vis, bank)
        score_t.append(time.perf_counter() - t0)
        t0 = time.perf_counter()
        present = (counts > 0)[0]
        masks = torch.zeros(int(present.sum()) + 1, len(cats), dtype=torch.bool)
        for k, j in enumerate(torch.nonzero(present).flatten().tolist(), start=1):
            masks[k, j] = True  # row 0: no removal, then one row per observed category
        zz, vv = model.encode(ids.expand(len(masks), -1, -1), counts.expand(len(masks), -1), masks)
        model.logits(zz, vv, bank)
        explain_t.append(time.perf_counter() - t0)
    ms = lambda v: {"median_ms": round(1000 * float(np.median(v)), 1), "p95_ms": round(1000 * float(np.percentile(v, 95)), 1)}
    return {"reports": n, "score_one_report": ms(score_t), "score_plus_category_explanation": ms(explain_t)}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    res = {"FR1": fr1(), "NFR2": nfr2(), "NFR3": {"split_seeds": [0, 1, 2]}, "NFR4": nfr4(), "NFR5_model": nfr5()}
    (OUT / "requirements.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    lines = ["# Requirement measurements", "",
             f"- FR1: {res['FR1']['reports']} reports x {res['FR1']['categories']} categories x "
             f"{res['FR1']['tokens_per_category']} tokens; {res['FR1']['reports_with_any_event']} with at least one event.", "",
             "| Split | Family overlap | sha256 overlap | Content overlap | Test families | Test ransomware / benign |",
             "|---|---|---|---|---|---|"]
    for k, v in res["NFR2"].items():
        lines.append(f"| {k} | {v['family_overlap']} | {v['sha256_overlap']} | {v['content_overlap']} | "
                     f"{v['test_families']} | {v['test_ransomware']} / {v['test_benign']} |")
    lines += ["", "| Run (exe_vrw) | Minutes per seed (s0/s1/s2) | Mean |", "|---|---|---|"]
    for k, v in res["NFR4"]["deep_runs"].items():
        lines.append(f"| {k} | {' / '.join(map(str, v['minutes_per_seed']))} | {v['mean_minutes']} |")
    lines += ["", f"- Baselines (seconds, mean over seeds): {res['NFR4']['baselines_seconds_mean']}; "
              f"TF-IDF build {res['NFR4']['tfidf_build_seconds_mean']} s", f"- Hardware: {res['NFR4']['hardware']}",
              f"- NFR5 (model part, {res['NFR5_model']['reports']} test reports): score {res['NFR5_model']['score_one_report']}, "
              f"score + category explanation {res['NFR5_model']['score_plus_category_explanation']}"]
    (OUT / "requirements.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
