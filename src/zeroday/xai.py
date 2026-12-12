"""Category-level explanations for the zero-day detector (guideline section "Test ve XAI").

For every test report of a trained run (frozen weights, prototype bank and threshold):

  * Category removal (occlusion): each observed category is hidden in turn (Transformer key mask,
    and the prototype similarity is averaged only over the remaining categories), the logit is
    recomputed, and drop = base logit - new logit.
  * Prototype similarity (proto head only): per-category cosine similarity to the nearest
    ransomware and nearest benign prototype; contribution = sim_ransomware - sim_benign.
  * Faithfulness check: hide the top-k categories ranked by (a) occlusion drop and (b) prototype
    contribution, and compare with hiding k random observed categories (several draws).
    Reported per outcome group (TP, FN, FP, TN): mean logit drop and, for flagged reports,
    the share whose decision flips below the threshold.
  * Insufficient telemetry: following the guideline, a report needs at least MIN_COMMON observed
    categories after removal; otherwise the removal is not scored and is counted instead.
  * Case studies: per-category tables for selected TP, FN and FP reports.

Outputs go to experiments/zeroday/xai/<run>/.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data import load_split  # noqa: E402
from proto import Detector, to_tensors  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
EXP = ROOT / "experiments" / "zeroday"
MIN_COMMON = 2


@torch.no_grad()
def run_model(model, part, bank, removed, batch=1024, details=False):
    """Logits for all rows with `removed` [N,C] bool hidden. With details=True also return the
    per-category similarities to the nearest ransomware / benign prototype."""
    logits, sim_r, sim_b = [], [], []
    for i in range(0, len(part["y"]), batch):
        idx = np.arange(i, min(i + batch, len(part["y"])))
        ids, counts = to_tensors(part, idx, "cpu")
        z, visible = model.encode(ids, counts, torch.from_numpy(removed[idx]))
        logit, det = model.logits(z, visible, bank)
        logits.append(logit)
        if details and det is not None:
            (pair_b, s_b), (pair_r, s_r) = det
            rows = torch.arange(len(idx))
            sim_b.append(s_b[rows, pair_b.argmax(1)])
            sim_r.append(s_r[rows, pair_r.argmax(1)])
    out = torch.cat(logits).numpy()
    if details:
        return out, (torch.cat(sim_r).numpy() if sim_r else None), (torch.cat(sim_b).numpy() if sim_b else None)
    return out


def topk_mask(score, present, k):
    """Hide the k highest-scoring observed categories per row."""
    s = np.where(present, score, -np.inf)
    order = np.argsort(-s, axis=1)[:, :k]
    mask = np.zeros_like(present)
    np.put_along_axis(mask, order, True, axis=1)
    return mask & present


def random_mask(present, k, rng):
    s = np.where(present, rng.random(present.shape), -np.inf)
    return topk_mask(s, present, k)


def explain_run(run, seed, args, out):
    ck = torch.load(EXP / "proto" / f"{run}_s{seed}" / "model.pt", weights_only=False)
    a = ck["args"]
    parts, cats = load_split(a["split"], int(a["split_seed"]), a.get("dataset", "dataset"))
    model = Detector(len(cats), int(a["width"]), head=a["head"], mask_empty=a.get("mask_empty") == "True")
    model.load_state_dict(ck["model"])
    model.eval()
    bank, thr = ck["bank"], float(ck["threshold"])
    test = parts["test"]
    y = test["y"]
    present = test["counts"] > 0
    n, c = present.shape
    none = np.zeros_like(present)

    base, sim_r, sim_b = run_model(model, test, bank, none, details=True)
    saved = np.load(EXP / "proto" / f"{run}_s{seed}" / "scores.npz")["test"]
    assert np.allclose(base, saved, atol=1e-3), "recomputed logits differ from saved scores"
    flagged = base > thr
    group = np.where(y == 1, np.where(flagged, "TP", "FN"), np.where(flagged, "FP", "TN"))
    n_present = present.sum(1)

    # single-category removal
    drop = np.full((n, c), np.nan)
    for j in range(c):
        mask = none.copy()
        mask[:, j] = present[:, j]
        ok = present[:, j] & (n_present - 1 >= MIN_COMMON)
        drop[ok, j] = (base - run_model(model, test, bank, mask))[ok]
    contrib = (sim_r - sim_b) if sim_r is not None else None

    rankings = {"occlusion": np.nan_to_num(drop, nan=-np.inf)}
    if contrib is not None:
        rankings["prototype"] = contrib
    rng = np.random.default_rng(seed)
    rows = []
    for k in range(1, args.max_k + 1):
        sufficient = n_present - k >= MIN_COMMON
        results = {}
        for name, score in rankings.items():
            results[name] = [base - run_model(model, test, bank, topk_mask(score, present, k))]
        results["random"] = [base - run_model(model, test, bank, random_mask(present, k, rng))
                             for _ in range(args.random_draws)]
        for name, drops in results.items():
            d = np.mean(drops, axis=0)
            flips = np.mean([(base - x) <= thr for x in drops], axis=0)  # new logit at/below threshold
            for g in ("TP", "FN", "FP", "TN"):
                sel = (group == g) & sufficient
                rows.append({"seed": seed, "k": k, "method": name, "group": g, "n": int(sel.sum()),
                             "insufficient": int(((group == g) & ~sufficient).sum()),
                             "mean_drop": float(d[sel].mean()) if sel.any() else np.nan,
                             "flip_rate": float(flips[sel].mean()) if sel.any() and g in ("TP", "FP") else np.nan})
        if "occlusion" in results:  # paired comparison against random, per report
            diff = results["occlusion"][0] - np.mean(results["random"], axis=0)
            for g in ("TP", "FP"):
                sel = (group == g) & sufficient
                rows.append({"seed": seed, "k": k, "method": "occlusion-minus-random", "group": g,
                             "n": int(sel.sum()), "mean_drop": float(diff[sel].mean()),
                             "flip_rate": float((diff[sel] > 0).mean())})
        if "prototype" in results:
            diff = results["prototype"][0] - np.mean(results["random"], axis=0)
            for g in ("TP", "FP"):
                sel = (group == g) & sufficient
                rows.append({"seed": seed, "k": k, "method": "prototype-minus-random", "group": g,
                             "n": int(sel.sum()), "mean_drop": float(diff[sel].mean()),
                             "flip_rate": float((diff[sel] > 0).mean())})

    # global category importance per group
    imp = []
    top1 = np.argmax(np.nan_to_num(drop, nan=-np.inf), axis=1)
    for g in ("TP", "FN", "FP", "TN"):
        sel = group == g
        for j, name in enumerate(cats):
            imp.append({"seed": seed, "group": g, "category": name,
                        "present_rate": float(present[sel, j].mean()),
                        "mean_drop": float(np.nanmean(drop[sel, j])) if np.isfinite(drop[sel, j]).any() else np.nan,
                        "top1_rate": float((top1[sel] == j).mean()),
                        "mean_contribution": float(contrib[sel, j].mean()) if contrib is not None else np.nan})

    np.savez_compressed(out / f"s{seed}_per_report.npz", base=base, drop=drop, threshold=thr,
                        contrib=contrib if contrib is not None else np.zeros(0),
                        sim_r=sim_r if sim_r is not None else np.zeros(0),
                        sim_b=sim_b if sim_b is not None else np.zeros(0),
                        present=present, counts=test["counts"], y=y, family=test["family"],
                        sha256=test["sha256"], group=group, categories=np.array(cats))
    return pd.DataFrame(rows), pd.DataFrame(imp)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run", default="guide_t64num_k4")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--max-k", type=int, default=3)
    ap.add_argument("--random-draws", type=int, default=5)
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    out = EXP / "xai" / args.run
    out.mkdir(parents=True, exist_ok=True)
    faith, imp = [], []
    for seed in args.seeds:
        f, i = explain_run(args.run, seed, args, out)
        faith.append(f)
        imp.append(i)
        print(f"seed {seed} done", flush=True)
    faith, imp = pd.concat(faith), pd.concat(imp)
    faith.to_csv(out / "faithfulness_runs.csv", index=False)
    imp.to_csv(out / "importance_runs.csv", index=False)
    fs = faith.groupby(["group", "method", "k"])[["mean_drop", "flip_rate", "n", "insufficient"]].agg(["mean", "std"])
    fs.columns = [f"{a}_{b}" for a, b in fs.columns]
    fs.round(4).to_csv(out / "faithfulness_summary.csv")
    isum = imp.groupby(["group", "category"])[["present_rate", "mean_drop", "top1_rate", "mean_contribution"]].mean()
    isum.round(4).to_csv(out / "importance_summary.csv")
    pd.set_option("display.width", 200)
    view = fs[["mean_drop_mean", "mean_drop_std", "flip_rate_mean"]]
    print(view.loc[["TP", "FP"]].round(3).to_string())
    print(isum.loc["TP"].sort_values("mean_drop", ascending=False).round(3).to_string())
    (out / "config.json").write_text(json.dumps(vars(args), indent=1))


if __name__ == "__main__":
    main()
