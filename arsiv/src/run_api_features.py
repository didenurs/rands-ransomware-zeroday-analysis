"""
API Features Experiment
=======================
Extracts loaded_modules (DLL names) and critical_api_calls (function names)
from the Cuckoo Sandbox JSON reports as an API-focused feature representation.

This provides a complementary view to the full 16-category behavioral tokenization,
isolating API-level signals (loaded DLLs + observed API functions).

Models: LR, SVM, RF, KNN, XGBoost, Deep MLP, 1D-CNN, Bi-LSTM
Scenarios: Known-Family (S1) and Zero-Day (S2)
"""

import os
import sys
import time
import json
import zipfile
import re
import numpy as np
import pandas as pd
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
from torch.utils.data import TensorDataset, DataLoader

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(os.path.join(PROJECT_ROOT, "src"))
from config import (
    DATA_DIR, OUTPUT_DIR, ZIP_PATH, ZIP_PASSWORD,
    SPLIT_SCENARIO1_CSV, SPLIT_SCENARIO2_CSV, RANDOM_SEED
)

API_CACHE = os.path.join(DATA_DIR, "api_features_cache.parquet")

# ─── DL Models ───────────────────────────────────────────────────────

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

class Conv1DNet(nn.Module):
    def __init__(self, seq_len=128):
        super().__init__()
        self.conv1 = nn.Conv1d(1, 64, kernel_size=5, padding=2)
        self.relu = nn.ReLU()
        self.pool = nn.MaxPool1d(2)
        self.conv2 = nn.Conv1d(64, 32, kernel_size=3, padding=1)
        pooled = seq_len // 2
        self.fc = nn.Sequential(
            nn.Linear(32 * pooled, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, 2)
        )
    def forward(self, x):
        x = x.unsqueeze(1)
        x = self.pool(self.relu(self.conv1(x)))
        x = self.relu(self.conv2(x))
        x = x.flatten(1)
        return self.fc(x)

class BiLSTMNet(nn.Module):
    def __init__(self, seq_len=16, feat_dim=8):
        super().__init__()
        self.seq_len = seq_len
        self.feat_dim = feat_dim
        self.lstm = nn.LSTM(feat_dim, 32, batch_first=True, bidirectional=True)
        self.fc = nn.Sequential(
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(32, 2)
        )
    def forward(self, x):
        x = x.view(-1, self.seq_len, self.feat_dim)
        out, _ = self.lstm(x)
        return self.fc(out[:, -1, :])

# ─── Helpers ─────────────────────────────────────────────────────────

def train_pytorch_model(model, train_loader, val_loader, epochs=15, lr=0.001):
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

def evaluate_predictions(y_true, y_pred, y_prob=None):
    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel()
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    fpr_val = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    roc = roc_auc_score(y_true, y_prob) if y_prob is not None else 0.0
    pr = average_precision_score(y_true, y_prob) if y_prob is not None else 0.0
    return {
        'Accuracy': round(float(acc), 6),
        'Precision': round(float(prec), 6),
        'Recall': round(float(rec), 6),
        'F1_Score': round(float(f1), 6),
        'FPR': round(float(fpr_val), 6),
        'ROC_AUC': round(float(roc), 6),
        'PR_AUC': round(float(pr), 6),
        'TP': int(tp), 'FP': int(fp), 'TN': int(tn), 'FN': int(fn)
    }

def predict_pytorch(model, loader):
    model.eval()
    preds, probs = [], []
    with torch.no_grad():
        for bx, _ in loader:
            out = model(bx)
            pr = torch.softmax(out, dim=1)
            preds.extend(pr.argmax(dim=1).numpy())
            probs.extend(pr[:, 1].numpy())
    return np.array(preds), np.array(probs)

# ─── API Feature Extraction ─────────────────────────────────────────

DLL_NAME_RE = re.compile(r'[/\\]([^/\\]+)$')

def normalize_module(path):
    m = DLL_NAME_RE.search(path)
    name = m.group(1) if m else path
    return name.lower().replace('.dll', '').replace('.exe', '').strip()

def extract_api_features(json_bytes):
    try:
        data = json.loads(json_bytes)
    except Exception:
        return ""

    tokens = []

    for mod in data.get('loaded_modules', []):
        if isinstance(mod, str) and mod.strip():
            tokens.append("MOD_" + normalize_module(mod))

    for api in data.get('critical_api_calls', []):
        if isinstance(api, str) and api.strip():
            tokens.append("API_" + api.strip())

    return " ".join(tokens)

def extract_chunk(chunk_tuples):
    results = []
    with zipfile.ZipFile(ZIP_PATH, 'r') as z:
        for sha256, fp in chunk_tuples:
            try:
                content = z.read(fp, pwd=ZIP_PASSWORD)
                features = extract_api_features(content)
                results.append((sha256, features))
            except Exception:
                results.append((sha256, ""))
    return results

def build_api_cache():
    if os.path.exists(API_CACHE):
        print(f"API cache exists at {API_CACHE}, loading...")
        return pd.read_parquet(API_CACHE)

    print("Extracting API features from ZIP (loaded_modules + critical_api_calls)...")
    df_s1 = pd.read_csv(SPLIT_SCENARIO1_CSV)
    tuples = list(zip(df_s1['SHA256'], df_s1['Filepath']))
    print(f"Total samples: {len(tuples)}")

    chunk_size = 1000
    chunks = [tuples[i:i+chunk_size] for i in range(0, len(tuples), chunk_size)]
    num_workers = min(10, os.cpu_count() or 4)

    t0 = time.time()
    all_results = []
    processed = 0

    with ProcessPoolExecutor(max_workers=num_workers) as executor:
        for chunk_res in executor.map(extract_chunk, chunks):
            all_results.extend(chunk_res)
            processed += len(chunk_res)
            if processed % 10000 == 0 or processed == len(tuples):
                elapsed = time.time() - t0
                speed = processed / elapsed if elapsed > 0 else 0
                print(f"  Progress: {processed}/{len(tuples)} ({processed/len(tuples)*100:.1f}%) "
                      f"- {speed:.0f} samples/sec")

    df = pd.DataFrame(all_results, columns=['SHA256', 'API_Tokens'])
    df.to_parquet(API_CACHE, index=False, compression='zstd')
    print(f"Saved API cache: {API_CACHE} ({os.path.getsize(API_CACHE)/(1024*1024):.1f} MB)")
    print(f"Extraction time: {(time.time()-t0)/60:.1f} min")

    non_empty = (df['API_Tokens'].str.len() > 0).sum()
    print(f"Non-empty API feature strings: {non_empty}/{len(df)}")

    return df

# ─── Experiment Runner ───────────────────────────────────────────────

def run_api_scenario(scenario_name, split_csv, df_api):
    print(f"\n{'='*60}")
    print(f"  API FEATURES — {scenario_name}")
    print(f"{'='*60}")

    df_split = pd.read_csv(split_csv)
    merged = pd.merge(df_split, df_api, on='SHA256', how='inner')

    empty_count = (merged['API_Tokens'].str.len() == 0).sum()
    if empty_count > 0:
        print(f"Warning: {empty_count} samples have empty API features")
        merged.loc[merged['API_Tokens'].str.len() == 0, 'API_Tokens'] = "EMPTY"

    train_mask = merged['Split'] == 'train'
    val_mask = merged['Split'] == 'val'
    test_mask = merged['Split'] == 'test'

    X_train_raw = merged.loc[train_mask, 'API_Tokens'].tolist()
    y_train = merged.loc[train_mask, 'Label'].values
    X_val_raw = merged.loc[val_mask, 'API_Tokens'].tolist()
    y_val = merged.loc[val_mask, 'Label'].values
    X_test_raw = merged.loc[test_mask, 'API_Tokens'].tolist()
    y_test = merged.loc[test_mask, 'Label'].values

    print(f"Train={len(X_train_raw)}, Val={len(X_val_raw)}, Test={len(X_test_raw)}")

    print("Fitting TF-IDF (max_features=15000) on training API tokens...")
    t0 = time.time()
    tfidf = TfidfVectorizer(max_features=15000, sublinear_tf=True, token_pattern=r'\S+')
    X_train_tfidf = tfidf.fit_transform(X_train_raw)
    X_val_tfidf = tfidf.transform(X_val_raw)
    X_test_tfidf = tfidf.transform(X_test_raw)
    actual_features = X_train_tfidf.shape[1]
    print(f"TF-IDF done in {time.time()-t0:.1f}s. Actual vocabulary size: {actual_features}")

    results = {}

    # ML Models
    print("  [LR] Training...")
    t0 = time.time()
    lr = LogisticRegression(max_iter=1000, C=1.0, random_state=RANDOM_SEED, n_jobs=-1)
    lr.fit(X_train_tfidf, y_train)
    y_pred = lr.predict(X_test_tfidf)
    y_prob = lr.predict_proba(X_test_tfidf)[:, 1]
    results['Logistic Regression'] = evaluate_predictions(y_test, y_pred, y_prob)
    results['Logistic Regression']['Train_Time_s'] = round(time.time() - t0, 2)

    print("  [SVM] Training...")
    t0 = time.time()
    base_svc = LinearSVC(C=1.0, dual=False, max_iter=2000, random_state=RANDOM_SEED)
    cal_svc = CalibratedClassifierCV(estimator=base_svc, cv=3)
    cal_svc.fit(X_train_tfidf, y_train)
    y_pred = cal_svc.predict(X_test_tfidf)
    y_prob = cal_svc.predict_proba(X_test_tfidf)[:, 1]
    results['SVM (Linear)'] = evaluate_predictions(y_test, y_pred, y_prob)
    results['SVM (Linear)']['Train_Time_s'] = round(time.time() - t0, 2)

    print("  [RF] Training...")
    t0 = time.time()
    rf = RandomForestClassifier(n_estimators=100, max_depth=25, n_jobs=6, random_state=RANDOM_SEED)
    rf.fit(X_train_tfidf, y_train)
    y_pred = rf.predict(X_test_tfidf)
    y_prob = rf.predict_proba(X_test_tfidf)[:, 1]
    results['Random Forest'] = evaluate_predictions(y_test, y_pred, y_prob)
    results['Random Forest']['Train_Time_s'] = round(time.time() - t0, 2)

    print("  [XGBoost] Training...")
    t0 = time.time()
    xgb_model = xgb.XGBClassifier(
        n_estimators=250, learning_rate=0.08, max_depth=6,
        tree_method='hist', early_stopping_rounds=15,
        eval_metric='logloss', random_state=RANDOM_SEED, n_jobs=6
    )
    xgb_model.fit(X_train_tfidf, y_train, eval_set=[(X_val_tfidf, y_val)], verbose=False)
    y_pred = xgb_model.predict(X_test_tfidf)
    y_prob = xgb_model.predict_proba(X_test_tfidf)[:, 1]
    results['XGBoost'] = evaluate_predictions(y_test, y_pred, y_prob)
    results['XGBoost']['Train_Time_s'] = round(time.time() - t0, 2)

    # SVD for KNN + DL
    n_svd = min(128, actual_features - 1) if actual_features > 1 else 1
    svd = TruncatedSVD(n_components=n_svd, random_state=RANDOM_SEED)
    X_tr_dl = svd.fit_transform(X_train_tfidf)
    X_va_dl = svd.transform(X_val_tfidf)
    X_te_dl = svd.transform(X_test_tfidf)

    print(f"  [KNN] Training (SVD dim={n_svd})...")
    t0 = time.time()
    knn = KNeighborsClassifier(n_neighbors=5, n_jobs=6)
    knn.fit(X_tr_dl, y_train)
    y_pred = knn.predict(X_te_dl)
    y_prob = knn.predict_proba(X_te_dl)[:, 1]
    results['KNN'] = evaluate_predictions(y_test, y_pred, y_prob)
    results['KNN']['Train_Time_s'] = round(time.time() - t0, 2)

    # DL Models
    X_tr_t = torch.tensor(X_tr_dl, dtype=torch.float32)
    X_va_t = torch.tensor(X_va_dl, dtype=torch.float32)
    X_te_t = torch.tensor(X_te_dl, dtype=torch.float32)
    y_tr_t = torch.tensor(y_train, dtype=torch.long)
    y_va_t = torch.tensor(y_val, dtype=torch.long)
    y_te_t = torch.tensor(y_test, dtype=torch.long)

    train_loader = DataLoader(TensorDataset(X_tr_t, y_tr_t), batch_size=256, shuffle=True)
    val_loader = DataLoader(TensorDataset(X_va_t, y_va_t), batch_size=512)
    test_loader = DataLoader(TensorDataset(X_te_t, y_te_t), batch_size=512)

    print(f"  [Deep MLP] Training (input={n_svd})...")
    t0 = time.time()
    torch.manual_seed(RANDOM_SEED)
    mlp = train_pytorch_model(DeepMLP(n_svd), train_loader, val_loader, epochs=12, lr=0.002)
    y_pred, y_prob = predict_pytorch(mlp, test_loader)
    results['Deep MLP'] = evaluate_predictions(y_test, y_pred, y_prob)
    results['Deep MLP']['Train_Time_s'] = round(time.time() - t0, 2)

    seq_cnn = n_svd if n_svd % 2 == 0 else n_svd + 1
    if seq_cnn != n_svd:
        pad = nn.ConstantPad1d((0, 1), 0)
        tl_c = DataLoader(TensorDataset(pad(X_tr_t.unsqueeze(1)).squeeze(1), y_tr_t), batch_size=256, shuffle=True)
        vl_c = DataLoader(TensorDataset(pad(X_va_t.unsqueeze(1)).squeeze(1), y_va_t), batch_size=512)
        tel_c = DataLoader(TensorDataset(pad(X_te_t.unsqueeze(1)).squeeze(1), y_te_t), batch_size=512)
    else:
        tl_c, vl_c, tel_c = train_loader, val_loader, test_loader

    print(f"  [1D-CNN] Training (seq_len={seq_cnn})...")
    t0 = time.time()
    torch.manual_seed(RANDOM_SEED)
    cnn = train_pytorch_model(Conv1DNet(seq_cnn), tl_c, vl_c, epochs=12, lr=0.001)
    y_pred, y_prob = predict_pytorch(cnn, tel_c)
    results['1D-CNN'] = evaluate_predictions(y_test, y_pred, y_prob)
    results['1D-CNN']['Train_Time_s'] = round(time.time() - t0, 2)

    def _factor(d):
        best = (d, 1)
        for f in range(2, int(d**0.5)+1):
            if d % f == 0:
                best = (d // f, f)
        return best

    lstm_seq, lstm_feat = _factor(n_svd)
    if lstm_seq * lstm_feat != n_svd:
        pad_size = (lstm_seq * lstm_feat) - n_svd
        _X_tr = torch.nn.functional.pad(X_tr_t, (0, pad_size))
        _X_va = torch.nn.functional.pad(X_va_t, (0, pad_size))
        _X_te = torch.nn.functional.pad(X_te_t, (0, pad_size))
        tl_l = DataLoader(TensorDataset(_X_tr, y_tr_t), batch_size=256, shuffle=True)
        vl_l = DataLoader(TensorDataset(_X_va, y_va_t), batch_size=512)
        tel_l = DataLoader(TensorDataset(_X_te, y_te_t), batch_size=512)
    else:
        tl_l, vl_l, tel_l = train_loader, val_loader, test_loader

    print(f"  [Bi-LSTM] Training (seq={lstm_seq}, feat={lstm_feat})...")
    t0 = time.time()
    torch.manual_seed(RANDOM_SEED)
    lstm = train_pytorch_model(BiLSTMNet(lstm_seq, lstm_feat), tl_l, vl_l, epochs=12, lr=0.002)
    y_pred, y_prob = predict_pytorch(lstm, tel_l)
    results['Bi-LSTM'] = evaluate_predictions(y_test, y_pred, y_prob)
    results['Bi-LSTM']['Train_Time_s'] = round(time.time() - t0, 2)

    for m, r in results.items():
        print(f"  {m}: F1={r['F1_Score']:.4f}, ROC-AUC={r['ROC_AUC']:.4f}, FPR={r['FPR']:.4f}")

    return results


def main():
    total_start = time.time()

    df_api = build_api_cache()
    print(f"API features loaded: {len(df_api)} samples")

    all_results = {}
    all_results['Scenario_1_Known_Family'] = run_api_scenario(
        "Scenario_1_Known_Family", SPLIT_SCENARIO1_CSV, df_api
    )
    all_results['Scenario_2_Zero_Day'] = run_api_scenario(
        "Scenario_2_Zero_Day", SPLIT_SCENARIO2_CSV, df_api
    )

    out_path = os.path.join(OUTPUT_DIR, "api_features_results.json")
    with open(out_path, 'w') as f:
        json.dump(all_results, f, indent=2)
    print(f"\nResults saved to {out_path}")

    rows = []
    for sc, models in all_results.items():
        for m, metrics in models.items():
            row = {'Scenario': sc, 'Model': m}
            row.update(metrics)
            rows.append(row)
    df = pd.DataFrame(rows)
    csv_path = os.path.join(OUTPUT_DIR, "api_features_results.csv")
    df.to_csv(csv_path, index=False)
    print(f"CSV saved to {csv_path}")

    total_time = time.time() - total_start
    print(f"\nTotal time: {total_time/60:.1f} minutes")


if __name__ == '__main__':
    main()
