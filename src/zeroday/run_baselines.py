"""Re-evaluate the TF-IDF baselines on the zero-day splits with the shared protocol.

Same features as the earlier thesis experiments (src/train_and_evaluate.py): TF-IDF over
the cached behaviour tokens, 15,000 features, sublinear tf, fitted on train only.
Models: Logistic Regression, Linear SVM, Random Forest, XGBoost, MLP on TruncatedSVD(128).
KNN, Conv1D and BiLSTM are not repeated (KNN is slow; the 1D models treat SVD components as
a sequence, which has no ordering meaning).

For every model we report:
  * "calibrated": the threshold is chosen on val at --fpr (default 1%), then frozen for test
    (the protocol required by the advisor);
  * "default": the threshold the earlier experiments used (probability 0.5 / margin 0),
    to show how much the realised FPR changes.

Output: experiments/zeroday/baselines/<split>_s<seed>.json      metrics for every model
        experiments/zeroday/baselines/<split>_s<seed>_scores.npz  val/test scores
        experiments/zeroday/baselines/summary.csv                 one row per run
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import xgboost as xgb
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluation import evaluate, run_protocol  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data_new"
OUT = ROOT / "experiments" / "zeroday" / "baselines"
SEED = 42


def mlp_scores(x_train, y_train, x_val, y_val, x_eval, seed):
    torch.manual_seed(seed)
    net = nn.Sequential(nn.Linear(x_train.shape[1], 256), nn.BatchNorm1d(256), nn.ReLU(),
                        nn.Dropout(0.3), nn.Linear(256, 64), nn.BatchNorm1d(64), nn.ReLU(),
                        nn.Dropout(0.2), nn.Linear(64, 1))
    opt = torch.optim.Adam(net.parameters(), lr=2e-3, weight_decay=1e-4)
    xt, yt = torch.tensor(x_train, dtype=torch.float32), torch.tensor(y_train, dtype=torch.float32)
    xv, yv = torch.tensor(x_val, dtype=torch.float32), torch.tensor(y_val, dtype=torch.float32)
    loss_fn = nn.BCEWithLogitsLoss()
    best, best_state = np.inf, None
    for _ in range(12):
        net.train()
        for idx in torch.randperm(len(xt)).split(256):
            opt.zero_grad()
            loss_fn(net(xt[idx]).squeeze(1), yt[idx]).backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            val_loss = float(loss_fn(net(xv).squeeze(1), yv))
        if val_loss < best:
            best, best_state = val_loss, {k: v.clone() for k, v in net.state_dict().items()}
    net.load_state_dict(best_state)
    with torch.no_grad():
        return [net(torch.tensor(x, dtype=torch.float32)).squeeze(1).numpy() for x in x_eval]


def run_split(name, seed, tokens, models, fpr):
    split = pd.read_csv(DATA / "zeroday" / "splits" / f"{name}_s{seed}.csv", keep_default_na=False)
    parts = {p: split[split.split == p] for p in ("train", "val", "test")}
    text = {p: tokens.loc[df.sha256].tolist() for p, df in parts.items()}
    y = {p: df.label.to_numpy() for p, df in parts.items()}
    fam = {p: df.family.to_numpy() for p, df in parts.items()}

    t0 = time.time()
    tfidf = TfidfVectorizer(max_features=15000, sublinear_tf=True, token_pattern=r"\S+",
                            lowercase=False, dtype=np.float32)
    x = {"train": tfidf.fit_transform(text["train"])}
    x["val"], x["test"] = tfidf.transform(text["val"]), tfidf.transform(text["test"])
    print(f"[{name}_s{seed}] tfidf {x['train'].shape} in {time.time() - t0:.0f}s", flush=True)

    scores, default_thr, times = {}, {}, {}
    for model in models:
        t0 = time.time()
        if model == "LogisticRegression":
            clf = LogisticRegression(max_iter=1000, C=1.0, random_state=SEED).fit(x["train"], y["train"])
            scores[model] = [clf.decision_function(x[p]) for p in ("val", "test")]
            default_thr[model] = 0.0  # logit 0 == probability 0.5
        elif model == "LinearSVM":
            clf = LinearSVC(C=1.0, dual=False, max_iter=2000, random_state=SEED).fit(x["train"], y["train"])
            scores[model] = [clf.decision_function(x[p]) for p in ("val", "test")]
            default_thr[model] = 0.0
        elif model == "RandomForest":
            clf = RandomForestClassifier(n_estimators=100, max_depth=25, n_jobs=8,
                                         random_state=SEED).fit(x["train"], y["train"])
            scores[model] = [clf.predict_proba(x[p])[:, 1] for p in ("val", "test")]
            default_thr[model] = 0.5
        elif model == "XGBoost":
            clf = xgb.XGBClassifier(n_estimators=250, learning_rate=0.08, max_depth=6,
                                    tree_method="hist", early_stopping_rounds=15,
                                    eval_metric="logloss", random_state=SEED, n_jobs=8)
            clf.fit(x["train"], y["train"], eval_set=[(x["val"], y["val"])], verbose=False)
            scores[model] = [clf.predict(x[p], output_margin=True) for p in ("val", "test")]
            default_thr[model] = 0.0
        elif model == "MLP_SVD":
            svd = TruncatedSVD(n_components=128, random_state=SEED)
            z = {"train": svd.fit_transform(x["train"])}
            z["val"], z["test"] = svd.transform(x["val"]), svd.transform(x["test"])
            scores[model] = mlp_scores(z["train"], y["train"], z["val"], y["val"],
                                       [z["val"], z["test"]], SEED)
            default_thr[model] = 0.0
        times[model] = round(time.time() - t0, 1)
        print(f"[{name}_s{seed}] {model} trained in {times[model]}s", flush=True)

    results = {"split": name, "seed": seed, "target_fpr": fpr, "models": {}}
    rows = []
    for model, (val_s, test_s) in scores.items():
        calibrated = run_protocol({"y": y["val"], "scores": val_s, "family": fam["val"]},
                                  {"y": y["test"], "scores": test_s, "family": fam["test"]},
                                  target_fpr=fpr, seed=seed)
        default, _ = evaluate(y["test"], test_s, fam["test"], default_thr[model], fpr, seed=seed)
        results["models"][model] = {"calibrated": calibrated, "default_threshold": default,
                                    "train_time_s": times[model]}
        t = calibrated["test"]
        rows.append({"split": name, "seed": seed, "model": model,
                     "family_macro_recall": t["family_macro_recall"],
                     "family_macro_recall_min10": t["family_macro_recall_min10"],
                     "sample_recall": t["sample_recall"], "test_fpr": t["fpr"],
                     "val_fpr": calibrated["val"]["fpr"], "auroc": t["auroc"],
                     "oracle_recall_at_fpr": t["oracle_recall_at_target_fpr"],
                     "families_fully_missed": t["families_fully_missed"],
                     "n_families": t["n_families"],
                     "default_thr_fpr": default["fpr"], "default_thr_recall": default["sample_recall"],
                     "train_time_s": times[model]})
        print(f"[{name}_s{seed}] {model:18s} famMacroR={t['family_macro_recall']:.3f} "
              f"R={t['sample_recall']:.3f} testFPR={t['fpr']:.4f} | default thr: "
              f"FPR={default['fpr']:.4f} R={default['sample_recall']:.3f}", flush=True)

    OUT.mkdir(parents=True, exist_ok=True)
    stem = OUT / f"{name}_s{seed}"
    stem.with_suffix(".json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    np.savez_compressed(f"{stem}_scores.npz", **{f"{m}_{p}": s for m, ss in scores.items()
                                                 for p, s in zip(("val", "test"), ss)},
                        y_val=y["val"], y_test=y["test"], fam_val=fam["val"], fam_test=fam["test"])
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--splits", nargs="+",
                        default=["exe_allfam", "exe_rw", "all_allfam", "all_rw"])
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--models", nargs="+",
                        default=["LogisticRegression", "LinearSVM", "XGBoost", "RandomForest", "MLP_SVD"])
    parser.add_argument("--fpr", type=float, default=0.01)
    args = parser.parse_args()

    t0 = time.time()
    cache = pd.read_parquet(DATA / "tokens_cache.parquet")
    tokens = pd.Series(cache.Tokens.fillna("").to_numpy(), index=cache.SHA256.str.lower())
    del cache
    print(f"token cache loaded in {time.time() - t0:.0f}s", flush=True)

    summary_path = OUT / "summary.csv"
    for name in args.splits:
        for seed in args.seeds:
            rows = run_split(name, seed, tokens, args.models, args.fpr)
            old = pd.read_csv(summary_path) if summary_path.exists() else pd.DataFrame()
            if len(old):
                old = old[~((old.split == name) & (old.seed == seed) & old.model.isin(args.models))]
            pd.concat([old, pd.DataFrame(rows)]).to_csv(summary_path, index=False)


if __name__ == "__main__":
    main()
