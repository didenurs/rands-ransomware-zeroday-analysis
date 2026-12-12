"""
Feature Selection Experiment
============================
Tests classification performance at different TF-IDF feature counts
using Chi-squared (SelectKBest) feature selection.

Feature counts: 100, 1000, 5000, 10000, 15000 (baseline)
Models: LR, SVM, RF, KNN, XGBoost, Deep MLP, 1D-CNN, Bi-LSTM
Scenarios: Known-Family (S1) and Zero-Day (S2)
"""

import os
import sys
import time
import json
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.feature_selection import SelectKBest, chi2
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
from config import DATA_DIR, OUTPUT_DIR, SPLIT_SCENARIO1_CSV, SPLIT_SCENARIO2_CSV, RANDOM_SEED

TOKENS_CACHE = os.path.join(DATA_DIR, "tokens_cache.parquet")
FEATURE_COUNTS = [100, 1000, 5000, 10000, 15000]
MAX_TFIDF = 15000

# ─── DL Models (parameterized dimensions) ────────────────────────────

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

# ─── Training & Evaluation ───────────────────────────────────────────

def train_pytorch_model(model, train_loader, val_loader, epochs=5, lr=0.001):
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

def dl_dim_config(k):
    if k <= 128:
        return k, None
    return 128, 128

def factor_for_lstm(dim):
    best = (dim, 1)
    for f in range(2, int(dim**0.5) + 1):
        if dim % f == 0:
            best = (dim // f, f)
    return best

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

# ─── Main Experiment Runner ──────────────────────────────────────────

def run_models_on_features(X_train, X_val, X_test, y_train, y_val, y_test, k):
    results = {}
    dl_dim, svd_n = dl_dim_config(k)

    # ── ML Models (on sparse k-dimensional features) ──
    print(f"    [LR] Training...")
    t0 = time.time()
    lr = LogisticRegression(max_iter=1000, C=1.0, random_state=RANDOM_SEED)
    lr.fit(X_train, y_train)
    y_pred = lr.predict(X_test)
    y_prob = lr.predict_proba(X_test)[:, 1]
    results['Logistic Regression'] = evaluate_predictions(y_test, y_pred, y_prob)
    results['Logistic Regression']['Train_Time_s'] = round(time.time() - t0, 2)
    print(f"      F1={results['Logistic Regression']['F1_Score']:.4f}")

    print(f"    [SVM] Training...")
    t0 = time.time()
    base_svc = LinearSVC(C=1.0, dual=False, max_iter=2000, random_state=RANDOM_SEED)
    cal_svc = CalibratedClassifierCV(estimator=base_svc, cv=3)
    cal_svc.fit(X_train, y_train)
    y_pred = cal_svc.predict(X_test)
    y_prob = cal_svc.predict_proba(X_test)[:, 1]
    results['SVM (Linear)'] = evaluate_predictions(y_test, y_pred, y_prob)
    results['SVM (Linear)']['Train_Time_s'] = round(time.time() - t0, 2)
    print(f"      F1={results['SVM (Linear)']['F1_Score']:.4f}")

    print(f"    [RF] Training...")
    t0 = time.time()
    rf = RandomForestClassifier(n_estimators=100, max_depth=25, n_jobs=6, random_state=RANDOM_SEED)
    rf.fit(X_train, y_train)
    y_pred = rf.predict(X_test)
    y_prob = rf.predict_proba(X_test)[:, 1]
    results['Random Forest'] = evaluate_predictions(y_test, y_pred, y_prob)
    results['Random Forest']['Train_Time_s'] = round(time.time() - t0, 2)
    print(f"      F1={results['Random Forest']['F1_Score']:.4f}")

    # ── SVD reduction for XGBoost + KNN + DL ──
    if svd_n is not None:
        svd = TruncatedSVD(n_components=svd_n, random_state=RANDOM_SEED)
        X_tr_dl = svd.fit_transform(X_train)
        X_va_dl = svd.transform(X_val)
        X_te_dl = svd.transform(X_test)
    else:
        X_tr_dl = X_train.toarray() if hasattr(X_train, 'toarray') else np.asarray(X_train)
        X_va_dl = X_val.toarray() if hasattr(X_val, 'toarray') else np.asarray(X_val)
        X_te_dl = X_test.toarray() if hasattr(X_test, 'toarray') else np.asarray(X_test)

    print(f"    [XGBoost] Training (SVD dim={X_tr_dl.shape[1]})...")
    t0 = time.time()
    xgb_model = xgb.XGBClassifier(
        n_estimators=250, learning_rate=0.08, max_depth=6,
        tree_method='hist', early_stopping_rounds=15,
        eval_metric='logloss', random_state=RANDOM_SEED, n_jobs=6
    )
    xgb_model.fit(X_tr_dl, y_train, eval_set=[(X_va_dl, y_val)], verbose=False)
    y_pred = xgb_model.predict(X_te_dl)
    y_prob = xgb_model.predict_proba(X_te_dl)[:, 1]
    results['XGBoost'] = evaluate_predictions(y_test, y_pred, y_prob)
    results['XGBoost']['Train_Time_s'] = round(time.time() - t0, 2)
    print(f"      F1={results['XGBoost']['F1_Score']:.4f}")

    print(f"    [KNN] Training (dim={X_tr_dl.shape[1]})...")
    t0 = time.time()
    knn = KNeighborsClassifier(n_neighbors=5, n_jobs=6)
    knn.fit(X_tr_dl, y_train)
    y_pred = knn.predict(X_te_dl)
    y_prob = knn.predict_proba(X_te_dl)[:, 1]
    results['KNN'] = evaluate_predictions(y_test, y_pred, y_prob)
    results['KNN']['Train_Time_s'] = round(time.time() - t0, 2)
    print(f"      F1={results['KNN']['F1_Score']:.4f}")

    # ── PyTorch DL Models ──
    X_tr_t = torch.tensor(X_tr_dl, dtype=torch.float32)
    X_va_t = torch.tensor(X_va_dl, dtype=torch.float32)
    X_te_t = torch.tensor(X_te_dl, dtype=torch.float32)
    y_tr_t = torch.tensor(y_train, dtype=torch.long)
    y_va_t = torch.tensor(y_val, dtype=torch.long)
    y_te_t = torch.tensor(y_test, dtype=torch.long)

    train_loader = DataLoader(TensorDataset(X_tr_t, y_tr_t), batch_size=256, shuffle=True)
    val_loader = DataLoader(TensorDataset(X_va_t, y_va_t), batch_size=512)
    test_loader = DataLoader(TensorDataset(X_te_t, y_te_t), batch_size=512)

    print(f"    [Deep MLP] Training (input={dl_dim})...")
    t0 = time.time()
    torch.manual_seed(RANDOM_SEED)
    mlp = train_pytorch_model(DeepMLP(dl_dim), train_loader, val_loader, epochs=5, lr=0.002)
    y_pred, y_prob = predict_pytorch(mlp, test_loader)
    results['Deep MLP'] = evaluate_predictions(y_test, y_pred, y_prob)
    results['Deep MLP']['Train_Time_s'] = round(time.time() - t0, 2)
    print(f"      F1={results['Deep MLP']['F1_Score']:.4f}")

    seq_len_cnn = dl_dim if dl_dim % 2 == 0 else dl_dim + 1
    if seq_len_cnn != dl_dim:
        pad_cnn = nn.ConstantPad1d((0, 1), 0)
        _train_loader_cnn = DataLoader(
            TensorDataset(pad_cnn(X_tr_t.unsqueeze(1)).squeeze(1), y_tr_t), batch_size=256, shuffle=True)
        _val_loader_cnn = DataLoader(
            TensorDataset(pad_cnn(X_va_t.unsqueeze(1)).squeeze(1), y_va_t), batch_size=512)
        _test_loader_cnn = DataLoader(
            TensorDataset(pad_cnn(X_te_t.unsqueeze(1)).squeeze(1), y_te_t), batch_size=512)
    else:
        _train_loader_cnn = train_loader
        _val_loader_cnn = val_loader
        _test_loader_cnn = test_loader

    print(f"    [1D-CNN] Training (seq_len={seq_len_cnn})...")
    t0 = time.time()
    torch.manual_seed(RANDOM_SEED)
    cnn = train_pytorch_model(Conv1DNet(seq_len_cnn), _train_loader_cnn, _val_loader_cnn, epochs=5, lr=0.001)
    y_pred, y_prob = predict_pytorch(cnn, _test_loader_cnn)
    results['1D-CNN'] = evaluate_predictions(y_test, y_pred, y_prob)
    results['1D-CNN']['Train_Time_s'] = round(time.time() - t0, 2)
    print(f"      F1={results['1D-CNN']['F1_Score']:.4f}")

    lstm_seq, lstm_feat = factor_for_lstm(dl_dim)
    if lstm_seq * lstm_feat != dl_dim:
        pad_size = (lstm_seq * lstm_feat) - dl_dim
        _X_tr_lstm = torch.nn.functional.pad(X_tr_t, (0, pad_size))
        _X_va_lstm = torch.nn.functional.pad(X_va_t, (0, pad_size))
        _X_te_lstm = torch.nn.functional.pad(X_te_t, (0, pad_size))
        _train_loader_lstm = DataLoader(TensorDataset(_X_tr_lstm, y_tr_t), batch_size=256, shuffle=True)
        _val_loader_lstm = DataLoader(TensorDataset(_X_va_lstm, y_va_t), batch_size=512)
        _test_loader_lstm = DataLoader(TensorDataset(_X_te_lstm, y_te_t), batch_size=512)
    else:
        _train_loader_lstm = train_loader
        _val_loader_lstm = val_loader
        _test_loader_lstm = test_loader

    print(f"    [Bi-LSTM] Training (seq={lstm_seq}, feat={lstm_feat})...")
    t0 = time.time()
    torch.manual_seed(RANDOM_SEED)
    lstm = train_pytorch_model(BiLSTMNet(lstm_seq, lstm_feat), _train_loader_lstm, _val_loader_lstm, epochs=5, lr=0.002)
    y_pred, y_prob = predict_pytorch(lstm, _test_loader_lstm)
    results['Bi-LSTM'] = evaluate_predictions(y_test, y_pred, y_prob)
    results['Bi-LSTM']['Train_Time_s'] = round(time.time() - t0, 2)
    print(f"      F1={results['Bi-LSTM']['F1_Score']:.4f}")

    return results


def save_checkpoint(all_results):
    out_json = os.path.join(OUTPUT_DIR, "feature_selection_results.json")
    with open(out_json, 'w') as f:
        json.dump(all_results, f, indent=2)
    rows = []
    for sc, feat_dict in all_results.items():
        for k, models in feat_dict.items():
            for m, metrics in models.items():
                row = {'Scenario': sc, 'Features': int(k), 'Model': m}
                row.update(metrics)
                rows.append(row)
    if rows:
        df = pd.DataFrame(rows)
        csv_path = os.path.join(OUTPUT_DIR, "feature_selection_results.csv")
        df.to_csv(csv_path, index=False)
    print(f"  [Checkpoint saved: {len(rows)} results]")


def run_feature_selection_scenario(scenario_name, split_csv, df_tokens, all_results):
    print(f"\n{'='*60}")
    print(f"  SCENARIO: {scenario_name}")
    print(f"{'='*60}")

    df_split = pd.read_csv(split_csv)
    merged = pd.merge(df_split, df_tokens, on='SHA256', how='inner')
    print(f"Merged samples: {len(merged)}")

    train_mask = merged['Split'] == 'train'
    val_mask = merged['Split'] == 'val'
    test_mask = merged['Split'] == 'test'

    X_train_raw = merged.loc[train_mask, 'Tokens'].tolist()
    y_train = merged.loc[train_mask, 'Label'].values
    X_val_raw = merged.loc[val_mask, 'Tokens'].tolist()
    y_val = merged.loc[val_mask, 'Label'].values
    X_test_raw = merged.loc[test_mask, 'Tokens'].tolist()
    y_test = merged.loc[test_mask, 'Label'].values

    print(f"Train={len(X_train_raw)}, Val={len(X_val_raw)}, Test={len(X_test_raw)}")

    print(f"\nFitting TF-IDF (max_features={MAX_TFIDF}) on training data...")
    t0 = time.time()
    tfidf = TfidfVectorizer(max_features=MAX_TFIDF, sublinear_tf=True, token_pattern=r'\S+')
    X_train_full = tfidf.fit_transform(X_train_raw)
    X_val_full = tfidf.transform(X_val_raw)
    X_test_full = tfidf.transform(X_test_raw)
    print(f"TF-IDF done in {time.time()-t0:.1f}s. Shape: {X_train_full.shape}")

    scenario_results = {}

    for k in FEATURE_COUNTS:
        print(f"\n  --- Feature Count: {k} ---")

        if k < MAX_TFIDF:
            print(f"  Applying Chi-squared selection (k={k})...")
            t0 = time.time()
            selector = SelectKBest(chi2, k=k)
            X_train_sel = selector.fit_transform(X_train_full, y_train)
            X_val_sel = selector.transform(X_val_full)
            X_test_sel = selector.transform(X_test_full)
            print(f"  Chi2 selection done in {time.time()-t0:.1f}s. Shape: {X_train_sel.shape}")
        else:
            X_train_sel = X_train_full
            X_val_sel = X_val_full
            X_test_sel = X_test_full
            print(f"  Using full {MAX_TFIDF} features (baseline)")

        model_results = run_models_on_features(
            X_train_sel, X_val_sel, X_test_sel,
            y_train, y_val, y_test, k
        )
        scenario_results[str(k)] = model_results
        all_results[scenario_name] = scenario_results
        save_checkpoint(all_results)

    return scenario_results


def main():
    total_start = time.time()

    print("Loading tokens cache...")
    df_tokens = pd.read_parquet(TOKENS_CACHE)
    print(f"Loaded {len(df_tokens)} tokenized samples.")

    all_results = {}

    run_feature_selection_scenario(
        "Scenario_1_Known_Family", SPLIT_SCENARIO1_CSV, df_tokens, all_results
    )
    run_feature_selection_scenario(
        "Scenario_2_Zero_Day", SPLIT_SCENARIO2_CSV, df_tokens, all_results
    )

    save_checkpoint(all_results)

    total_time = time.time() - total_start
    print(f"\nTotal experiment time: {total_time/60:.1f} minutes")


if __name__ == '__main__':
    main()
