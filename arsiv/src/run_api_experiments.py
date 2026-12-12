"""
PE Static API Experiments
=========================
Two feature representations extracted from RanDS Cuckoo JSON reports:

Experiment 1 — PE Static APIs (Raw):
    critical_api_calls + loaded_modules with original names, prefixed.

Experiment 2 — PE Static Demangled APIs (Normalized):
    Same fields with A/W suffix removal, Nt/Zw prefix normalization,
    module name cleaning, api-ms-win-* grouping, and lowercasing.

Pipeline:
    ML  (LR, SVM, RF, KNN, XGBoost, Deep MLP) → TF-IDF features
    DL  (1D-CNN, Bi-LSTM) → Sequential token embeddings with truncation

Scenarios: Known-Family (S1) and Zero-Day (S2)
"""

import os
import sys
import time
import json
import re
import zipfile
import numpy as np
import pandas as pd
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, roc_auc_score, average_precision_score
)
import xgboost as xgb
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(os.path.join(PROJECT_ROOT, "src"))
from config import (
    DATA_DIR, OUTPUT_DIR, ZIP_PATH, ZIP_PASSWORD,
    SPLIT_SCENARIO1_CSV, SPLIT_SCENARIO2_CSV, RANDOM_SEED
)

CACHE_PATH = os.path.join(DATA_DIR, "api_experiments_cache.parquet")
MAX_SEQ_LEN = 64
EMBED_DIM = 64
TFIDF_MAX = 15000
SVD_DIM = 128
DL_EPOCHS = 5
BATCH_SIZE = 256

# ─── Demangling / Normalization ──────────────────────────────────────

DLL_RE = re.compile(r'[/\\]([^/\\]+)$')


def demangle_api(name):
    name = name.strip()
    if len(name) > 3 and name[-1] in ('A', 'W') and name[-2].islower():
        name = name[:-1]
    if len(name) > 3 and name[:2] in ('Nt', 'Zw') and name[2].isupper():
        name = name[2:]
    return name.lower()


def clean_module(name):
    m = DLL_RE.search(name)
    n = m.group(1) if m else name
    return n.lower().replace('.dll', '').replace('.exe', '').strip()


def clean_module_demangled(name):
    n = clean_module(name)
    n = n.replace('.ni', '')
    if n.startswith('api-ms-win-'):
        parts = n.replace('api-ms-win-', '').split('-')
        n = 'apiset_' + '_'.join(parts[:2]) if len(parts) >= 2 else n
    return n


# ─── Feature Extraction (from single JSON) ──────────────────────────

def extract_features(json_bytes):
    try:
        data = json.loads(json_bytes)
    except Exception:
        return "", ""

    raw_tokens = []
    dem_tokens = []

    for api in data.get('critical_api_calls', []):
        if isinstance(api, str) and api.strip():
            raw_tokens.append("API_" + api.strip())
            dem_tokens.append("API_" + demangle_api(api))

    for mod in data.get('loaded_modules', []):
        if isinstance(mod, str) and mod.strip():
            raw_tokens.append("MOD_" + clean_module(mod))
            dem_tokens.append("MOD_" + clean_module_demangled(mod))

    return " ".join(raw_tokens), " ".join(dem_tokens)


# ─── ZIP Extraction with Caching ────────────────────────────────────

def _extract_chunk(chunk_tuples):
    results = []
    with zipfile.ZipFile(ZIP_PATH, 'r') as z:
        for sha256, fp in chunk_tuples:
            try:
                content = z.read(fp, pwd=ZIP_PASSWORD)
                raw, dem = extract_features(content)
                results.append((sha256, raw, dem))
            except Exception:
                results.append((sha256, "", ""))
    return results


def build_cache():
    if os.path.exists(CACHE_PATH):
        print(f"Cache found: {CACHE_PATH}")
        return pd.read_parquet(CACHE_PATH)

    print("Extracting API features from ZIP...")
    df_s1 = pd.read_csv(SPLIT_SCENARIO1_CSV)
    tuples = list(zip(df_s1['SHA256'], df_s1['Filepath']))
    print(f"Total samples: {len(tuples)}")

    chunk_size = 1000
    chunks = [tuples[i:i + chunk_size] for i in range(0, len(tuples), chunk_size)]
    num_workers = min(8, os.cpu_count() or 4)

    t0 = time.time()
    all_results = []
    processed = 0

    with ProcessPoolExecutor(max_workers=num_workers) as executor:
        for chunk_res in executor.map(_extract_chunk, chunks):
            all_results.extend(chunk_res)
            processed += len(chunk_res)
            if processed % 10000 == 0 or processed == len(tuples):
                elapsed = time.time() - t0
                speed = processed / elapsed if elapsed > 0 else 0
                print(f"  {processed}/{len(tuples)} ({processed / len(tuples) * 100:.1f}%) "
                      f"- {speed:.0f} samples/sec")

    df = pd.DataFrame(all_results, columns=['SHA256', 'RawTokens', 'DemangledTokens'])
    df.to_parquet(CACHE_PATH, index=False, compression='zstd')
    elapsed = time.time() - t0
    print(f"Cache saved: {CACHE_PATH} - {elapsed / 60:.1f} min")

    non_empty = (df['RawTokens'].str.len() > 0).sum()
    print(f"Non-empty samples: {non_empty}/{len(df)} ({non_empty / len(df) * 100:.1f}%)")
    return df


# ─── DL Model Definitions ───────────────────────────────────────────

class DeepMLP(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 2)
        )

    def forward(self, x):
        return self.net(x)


class SeqCNN(nn.Module):
    def __init__(self, vocab_size, embed_dim=EMBED_DIM):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size + 1, embed_dim, padding_idx=0)
        self.conv1 = nn.Conv1d(embed_dim, 128, kernel_size=5, padding=2)
        self.bn1 = nn.BatchNorm1d(128)
        self.conv2 = nn.Conv1d(128, 64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm1d(64)
        self.pool = nn.AdaptiveMaxPool1d(1)
        self.fc = nn.Sequential(
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(32, 2)
        )

    def forward(self, x):
        x = self.embedding(x)
        x = x.permute(0, 2, 1)
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        x = self.pool(x).squeeze(-1)
        return self.fc(x)


class SeqBiLSTM(nn.Module):
    def __init__(self, vocab_size, embed_dim=EMBED_DIM, hidden_dim=32):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size + 1, embed_dim, padding_idx=0)
        self.lstm = nn.LSTM(embed_dim, hidden_dim, batch_first=True, bidirectional=True)
        self.fc = nn.Sequential(
            nn.Linear(hidden_dim * 2, 32),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(32, 2)
        )

    def forward(self, x):
        x = self.embedding(x)
        out, _ = self.lstm(x)
        return self.fc(out[:, -1, :])


# ─── Training & Evaluation Helpers ───────────────────────────────────

def evaluate_predictions(y_true, y_pred, y_prob=None):
    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel()
    fpr_val = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    roc = roc_auc_score(y_true, y_prob) if y_prob is not None else 0.0
    pr = average_precision_score(y_true, y_prob) if y_prob is not None else 0.0
    return {
        'Accuracy': round(float(accuracy_score(y_true, y_pred)), 6),
        'Precision': round(float(precision_score(y_true, y_pred, zero_division=0)), 6),
        'Recall': round(float(recall_score(y_true, y_pred, zero_division=0)), 6),
        'F1_Score': round(float(f1_score(y_true, y_pred, zero_division=0)), 6),
        'FPR': round(float(fpr_val), 6),
        'ROC_AUC': round(float(roc), 6),
        'PR_AUC': round(float(pr), 6),
        'TP': int(tp), 'FP': int(fp), 'TN': int(tn), 'FN': int(fn)
    }


def train_pytorch(model, train_loader, val_loader, epochs=DL_EPOCHS, lr=0.001):
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    best_loss, best_weights = float('inf'), None

    for _ in range(epochs):
        model.train()
        for bx, by in train_loader:
            optimizer.zero_grad()
            loss = criterion(model(bx), by)
            loss.backward()
            optimizer.step()

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for bx, by in val_loader:
                val_loss += criterion(model(bx), by).item() * bx.size(0)
        val_loss /= len(val_loader.dataset)
        if val_loss < best_loss:
            best_loss = val_loss
            best_weights = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    if best_weights:
        model.load_state_dict(best_weights)
    return model


def predict_pytorch(model, loader):
    model.eval()
    preds, probs = [], []
    with torch.no_grad():
        for bx, *_ in loader:
            out = model(bx)
            pr = torch.softmax(out, dim=1)
            preds.extend(pr.argmax(dim=1).numpy())
            probs.extend(pr[:, 1].numpy())
    return np.array(preds), np.array(probs)


# ─── Vocabulary & Sequence Encoding ──────────────────────────────────

def build_vocab(token_lists, min_freq=2):
    counter = Counter()
    for tokens in token_lists:
        counter.update(tokens)
    vocab = {tok: idx + 1 for idx, (tok, cnt) in
             enumerate(counter.most_common()) if cnt >= min_freq}
    return vocab


def encode_sequences(token_lists, vocab, max_len=MAX_SEQ_LEN):
    encoded = np.zeros((len(token_lists), max_len), dtype=np.int64)
    for i, tokens in enumerate(token_lists):
        ids = [vocab.get(t, 0) for t in tokens[:max_len]]
        encoded[i, :len(ids)] = ids
    return encoded


# ─── Main Experiment Runner ──────────────────────────────────────────

def run_experiment(experiment_name, token_col, split_csv, df_cache):
    print(f"\n{'=' * 70}")
    print(f"  {experiment_name}")
    print(f"{'=' * 70}")

    df_split = pd.read_csv(split_csv)
    merged = pd.merge(df_split, df_cache[['SHA256', token_col]], on='SHA256', how='inner')

    empty_mask = merged[token_col].str.len() == 0
    if empty_mask.sum() > 0:
        print(f"  Warning: {empty_mask.sum()} empty samples -> replaced with 'EMPTY'")
        merged.loc[empty_mask, token_col] = "EMPTY"

    train_m = merged['Split'] == 'train'
    val_m = merged['Split'] == 'val'
    test_m = merged['Split'] == 'test'

    X_train_raw = merged.loc[train_m, token_col].tolist()
    y_train = merged.loc[train_m, 'Label'].values
    X_val_raw = merged.loc[val_m, token_col].tolist()
    y_val = merged.loc[val_m, 'Label'].values
    X_test_raw = merged.loc[test_m, token_col].tolist()
    y_test = merged.loc[test_m, 'Label'].values

    print(f"  Train={len(X_train_raw)}, Val={len(X_val_raw)}, Test={len(X_test_raw)}")

    results = {}

    # ── TF-IDF Features ──────────────────────────────────────────────
    print("\n  Fitting TF-IDF...")
    t0 = time.time()
    tfidf = TfidfVectorizer(max_features=TFIDF_MAX, sublinear_tf=True, token_pattern=r'\S+')
    X_train_tfidf = tfidf.fit_transform(X_train_raw)
    X_val_tfidf = tfidf.transform(X_val_raw)
    X_test_tfidf = tfidf.transform(X_test_raw)
    vocab_size_tfidf = X_train_tfidf.shape[1]
    print(f"  TF-IDF vocabulary: {vocab_size_tfidf} - {time.time() - t0:.1f}s")

    # ── ML Models (sparse TF-IDF) ────────────────────────────────────

    print("  [LR] Training...")
    t0 = time.time()
    lr_model = LogisticRegression(max_iter=1000, C=1.0, random_state=RANDOM_SEED)
    lr_model.fit(X_train_tfidf, y_train)
    y_pred = lr_model.predict(X_test_tfidf)
    y_prob = lr_model.predict_proba(X_test_tfidf)[:, 1]
    results['Logistic Regression'] = evaluate_predictions(y_test, y_pred, y_prob)
    results['Logistic Regression']['Train_Time_s'] = round(time.time() - t0, 2)
    print(f"    F1={results['Logistic Regression']['F1_Score']:.4f}")

    print("  [SVM] Training...")
    t0 = time.time()
    base_svc = LinearSVC(C=1.0, dual=False, max_iter=2000, random_state=RANDOM_SEED)
    cal_svc = CalibratedClassifierCV(estimator=base_svc, cv=3)
    cal_svc.fit(X_train_tfidf, y_train)
    y_pred = cal_svc.predict(X_test_tfidf)
    y_prob = cal_svc.predict_proba(X_test_tfidf)[:, 1]
    results['SVM (Linear)'] = evaluate_predictions(y_test, y_pred, y_prob)
    results['SVM (Linear)']['Train_Time_s'] = round(time.time() - t0, 2)
    print(f"    F1={results['SVM (Linear)']['F1_Score']:.4f}")

    print("  [RF] Training...")
    t0 = time.time()
    rf = RandomForestClassifier(n_estimators=100, max_depth=25, n_jobs=6, random_state=RANDOM_SEED)
    rf.fit(X_train_tfidf, y_train)
    y_pred = rf.predict(X_test_tfidf)
    y_prob = rf.predict_proba(X_test_tfidf)[:, 1]
    results['Random Forest'] = evaluate_predictions(y_test, y_pred, y_prob)
    results['Random Forest']['Train_Time_s'] = round(time.time() - t0, 2)
    print(f"    F1={results['Random Forest']['F1_Score']:.4f}")

    # ── SVD for KNN, XGBoost, Deep MLP ────────────────────────────────
    n_svd = min(SVD_DIM, vocab_size_tfidf - 1)
    svd = TruncatedSVD(n_components=n_svd, random_state=RANDOM_SEED)
    X_tr_svd = svd.fit_transform(X_train_tfidf)
    X_va_svd = svd.transform(X_val_tfidf)
    X_te_svd = svd.transform(X_test_tfidf)

    print(f"  [XGBoost] Training (SVD dim={n_svd})...")
    t0 = time.time()
    xgb_model = xgb.XGBClassifier(
        n_estimators=250, learning_rate=0.08, max_depth=6,
        tree_method='hist', early_stopping_rounds=15,
        eval_metric='logloss', random_state=RANDOM_SEED, n_jobs=6
    )
    xgb_model.fit(X_tr_svd, y_train, eval_set=[(X_va_svd, y_val)], verbose=False)
    y_pred = xgb_model.predict(X_te_svd)
    y_prob = xgb_model.predict_proba(X_te_svd)[:, 1]
    results['XGBoost'] = evaluate_predictions(y_test, y_pred, y_prob)
    results['XGBoost']['Train_Time_s'] = round(time.time() - t0, 2)
    print(f"    F1={results['XGBoost']['F1_Score']:.4f}")

    print(f"  [KNN] Training (SVD dim={n_svd})...")
    t0 = time.time()
    knn = KNeighborsClassifier(n_neighbors=5, n_jobs=6)
    knn.fit(X_tr_svd, y_train)
    y_pred = knn.predict(X_te_svd)
    y_prob = knn.predict_proba(X_te_svd)[:, 1]
    results['KNN'] = evaluate_predictions(y_test, y_pred, y_prob)
    results['KNN']['Train_Time_s'] = round(time.time() - t0, 2)
    print(f"    F1={results['KNN']['F1_Score']:.4f}")

    # ── Deep MLP (TF-IDF + SVD) ──────────────────────────────────────
    X_tr_t = torch.tensor(X_tr_svd, dtype=torch.float32)
    X_va_t = torch.tensor(X_va_svd, dtype=torch.float32)
    X_te_t = torch.tensor(X_te_svd, dtype=torch.float32)
    y_tr_t = torch.tensor(y_train, dtype=torch.long)
    y_va_t = torch.tensor(y_val, dtype=torch.long)
    y_te_t = torch.tensor(y_test, dtype=torch.long)

    tfidf_train_loader = DataLoader(TensorDataset(X_tr_t, y_tr_t), batch_size=BATCH_SIZE, shuffle=True)
    tfidf_val_loader = DataLoader(TensorDataset(X_va_t, y_va_t), batch_size=512)
    tfidf_test_loader = DataLoader(TensorDataset(X_te_t, y_te_t), batch_size=512)

    print(f"  [Deep MLP] Training (input={n_svd})...")
    t0 = time.time()
    torch.manual_seed(RANDOM_SEED)
    mlp = train_pytorch(DeepMLP(n_svd), tfidf_train_loader, tfidf_val_loader, epochs=DL_EPOCHS, lr=0.002)
    y_pred, y_prob = predict_pytorch(mlp, tfidf_test_loader)
    results['Deep MLP'] = evaluate_predictions(y_test, y_pred, y_prob)
    results['Deep MLP']['Train_Time_s'] = round(time.time() - t0, 2)
    print(f"    F1={results['Deep MLP']['F1_Score']:.4f}")

    # ── Sequential Features for CNN / Bi-LSTM ────────────────────────
    print(f"\n  Building vocabulary for sequential models (max_seq_len={MAX_SEQ_LEN})...")
    train_token_lists = [s.split() for s in X_train_raw]
    val_token_lists = [s.split() for s in X_val_raw]
    test_token_lists = [s.split() for s in X_test_raw]

    vocab = build_vocab(train_token_lists, min_freq=2)
    vocab_size = len(vocab)
    print(f"  Sequential vocabulary: {vocab_size} tokens")

    seq_train = encode_sequences(train_token_lists, vocab, MAX_SEQ_LEN)
    seq_val = encode_sequences(val_token_lists, vocab, MAX_SEQ_LEN)
    seq_test = encode_sequences(test_token_lists, vocab, MAX_SEQ_LEN)

    seq_tr_t = torch.tensor(seq_train, dtype=torch.long)
    seq_va_t = torch.tensor(seq_val, dtype=torch.long)
    seq_te_t = torch.tensor(seq_test, dtype=torch.long)

    seq_train_loader = DataLoader(TensorDataset(seq_tr_t, y_tr_t), batch_size=BATCH_SIZE, shuffle=True)
    seq_val_loader = DataLoader(TensorDataset(seq_va_t, y_va_t), batch_size=512)
    seq_test_loader = DataLoader(TensorDataset(seq_te_t, y_te_t), batch_size=512)

    print(f"  [1D-CNN] Training (seq, vocab={vocab_size}, embed={EMBED_DIM})...")
    t0 = time.time()
    torch.manual_seed(RANDOM_SEED)
    cnn = train_pytorch(SeqCNN(vocab_size, EMBED_DIM), seq_train_loader, seq_val_loader, epochs=DL_EPOCHS, lr=0.001)
    y_pred, y_prob = predict_pytorch(cnn, seq_test_loader)
    results['1D-CNN'] = evaluate_predictions(y_test, y_pred, y_prob)
    results['1D-CNN']['Train_Time_s'] = round(time.time() - t0, 2)
    results['1D-CNN']['Seq_Len'] = MAX_SEQ_LEN
    results['1D-CNN']['Vocab_Size'] = vocab_size
    print(f"    F1={results['1D-CNN']['F1_Score']:.4f}")

    print(f"  [Bi-LSTM] Training (seq, vocab={vocab_size}, embed={EMBED_DIM})...")
    t0 = time.time()
    torch.manual_seed(RANDOM_SEED)
    lstm = train_pytorch(SeqBiLSTM(vocab_size, EMBED_DIM), seq_train_loader, seq_val_loader, epochs=DL_EPOCHS, lr=0.002)
    y_pred, y_prob = predict_pytorch(lstm, seq_test_loader)
    results['Bi-LSTM'] = evaluate_predictions(y_test, y_pred, y_prob)
    results['Bi-LSTM']['Train_Time_s'] = round(time.time() - t0, 2)
    results['Bi-LSTM']['Seq_Len'] = MAX_SEQ_LEN
    results['Bi-LSTM']['Vocab_Size'] = vocab_size
    print(f"    F1={results['Bi-LSTM']['F1_Score']:.4f}")

    # ── Summary ──────────────────────────────────────────────────────
    print(f"\n  {'Model':<22} {'F1':>8} {'ROC-AUC':>10} {'FPR':>8} {'Time':>8}")
    print(f"  {'-' * 60}")
    for m, r in results.items():
        print(f"  {m:<22} {r['F1_Score']:>8.4f} {r['ROC_AUC']:>10.4f} "
              f"{r['FPR']:>8.4f} {r['Train_Time_s']:>7.1f}s")

    return results


def save_results(all_results):
    out_json = os.path.join(OUTPUT_DIR, "api_experiments_results.json")
    with open(out_json, 'w') as f:
        json.dump(all_results, f, indent=2)

    rows = []
    for exp_name, scenarios in all_results.items():
        for sc_name, models in scenarios.items():
            for model_name, metrics in models.items():
                row = {'Experiment': exp_name, 'Scenario': sc_name, 'Model': model_name}
                row.update(metrics)
                rows.append(row)
    df_out = pd.DataFrame(rows)
    out_csv = os.path.join(OUTPUT_DIR, "api_experiments_results.csv")
    df_out.to_csv(out_csv, index=False)
    print(f"  [Checkpoint saved: {len(rows)} model results]")


def main():
    total_start = time.time()

    df_cache = build_cache()
    print(f"Cached samples: {len(df_cache)}")

    all_results = {}

    experiments = [
        ('PE_Static_APIs', 'RawTokens', [
            ("PE Static APIs - Scenario 1 (Known-Family)", SPLIT_SCENARIO1_CSV, 'Scenario_1_Known_Family'),
            ("PE Static APIs - Scenario 2 (Zero-Day)", SPLIT_SCENARIO2_CSV, 'Scenario_2_Zero_Day'),
        ]),
        ('PE_Static_Demangled_APIs', 'DemangledTokens', [
            ("PE Static Demangled APIs - Scenario 1 (Known-Family)", SPLIT_SCENARIO1_CSV, 'Scenario_1_Known_Family'),
            ("PE Static Demangled APIs - Scenario 2 (Zero-Day)", SPLIT_SCENARIO2_CSV, 'Scenario_2_Zero_Day'),
        ]),
    ]

    for exp_key, token_col, scenarios in experiments:
        all_results[exp_key] = {}
        for label, split_csv, sc_key in scenarios:
            all_results[exp_key][sc_key] = run_experiment(
                label, token_col, split_csv, df_cache
            )
            save_results(all_results)

    print(f"\nJSON: {os.path.join(OUTPUT_DIR, 'api_experiments_results.json')}")
    print(f"CSV:  {os.path.join(OUTPUT_DIR, 'api_experiments_results.csv')}")

    total_time = time.time() - total_start
    print(f"\nTotal experiment time: {total_time / 60:.1f} minutes")


if __name__ == '__main__':
    main()
