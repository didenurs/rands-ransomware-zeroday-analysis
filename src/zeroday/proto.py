"""Episodic prototype detector for unseen ransomware families (revised from rands.py).

Model
  * Per category: mean of learned token embeddings (EmbeddingBag, Deep Sets phi), then an
    MLP (rho), plus a category embedding and a log(1 + count) embedding.
  * A Transformer encoder lets the 16 category vectors attend to each other; the output is
    L2-normalised per category -> z [B, C, d].
  * head="proto": KMeans prototypes per class over support reports (each prototype keeps a
    separate centre per category). Query-prototype similarity = mean per-category cosine.
    Class score = normalised log-sum-exp over prototypes (temperature 0.15).
    logit = exp(scale) * (ransomware_score - benign_score) + bias.
  * head="linear": the same encoder with a linear layer on the flattened z (ablation that
    tests whether prototype matching itself helps).

Training (episodic)
  * family-out (main): query families are absent from the support bank of the episode.
  * family-in (ablation): query families also appear in the support bank (with different
    samples). Episode sizes are matched between the two modes.
  * Loss = BCE + rank_weight * hinge(margin - ransomware_logit + hardest benign logits).
  * Sampling is family-balanced: at most `shots` samples per family per episode, so very
    large families (Loki, MSIL) do not dominate training.

Model selection and test follow src/zeroday/evaluation.py: after every epoch the bank is
rebuilt from train, the threshold is set at 1% FPR on val benign, and the epoch with the
best val family-macro recall is kept. Test uses the frozen bank, weights and threshold.

Changes from the starter code: correct RanDS category names (via build_dataset.py),
distinct-token input, sample-balanced family-disjoint splits, configurable prototype count,
size-matched family-in ablation, linear-head ablation, shared evaluation with CIs, no
missing-category masking by default (RanDS always has all keys; masking is used only for XAI).
--mask-empty follows the guideline exactly: 0-event categories are hidden from the Transformer,
prototype centres average only observed members, and a query-prototype match uses only categories
observed on both sides (at least MIN_COMMON = 2; matches below that are left out).
"""
import argparse
import json
import math
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from sklearn.cluster import KMeans
from torch import nn
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data import load_split  # noqa: E402
from evaluation import evaluate, run_protocol, threshold_at_fpr  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
VOCAB = 65536
TEMP = 0.15
MIN_COMMON = 2  # guideline: at least two common categories for a query-prototype match


class Detector(nn.Module):
    def __init__(self, n_cat, width=64, layers=2, heads=4, dropout=0.1, head="proto", mask_empty=False):
        super().__init__()
        self.head_type = head
        self.mask_empty = mask_empty  # guideline: unobserved (0-event) categories are hidden
        self.bag = nn.EmbeddingBag(VOCAB, width, mode="mean", padding_idx=0)
        self.rho = nn.Sequential(nn.Linear(width, width), nn.GELU())
        self.category = nn.Parameter(torch.randn(n_cat, width) * 0.02)
        self.count = nn.Linear(1, width)
        layer = nn.TransformerEncoderLayer(width, heads, 2 * width, dropout,
                                           batch_first=True, norm_first=True)
        self.transformer = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.scale = nn.Parameter(torch.tensor(2.0))
        self.bias = nn.Parameter(torch.tensor(0.0))
        self.linear = nn.Linear(n_cat * width, 1) if head == "linear" else None

    def encode(self, ids, counts, removed=None):
        """ids [B,C,T] int64, counts [B,C]; removed [B,C] bool marks categories hidden for XAI."""
        b, c, t = ids.shape
        if self.mask_empty:
            empty = counts == 0
            removed = empty if removed is None else (removed | empty)
        pooled = self.bag(ids.reshape(b * c, t)).view(b, c, -1)
        x = self.rho(pooled) + self.category + self.count(torch.log1p(counts.float()).unsqueeze(-1))
        h = self.transformer(x, src_key_padding_mask=removed)
        z = F.normalize(h, dim=-1)
        visible = torch.ones(b, c, dtype=torch.bool, device=ids.device) if removed is None else ~removed
        return z * visible.unsqueeze(-1), visible

    def logits(self, z, visible, bank=None):
        if self.head_type == "linear":
            return self.linear(z.flatten(1)).squeeze(1), None
        pooled, details = [], []
        for entry in bank:  # bank = (benign, ransomware); each [K,C,d] or ([K,C,d], valid [K,C])
            if isinstance(entry, (tuple, list)):
                # guideline: compare only categories observed in both the query and the prototype,
                # a match needs >= MIN_COMMON common categories, invalid matches are left out
                centers, valid = entry
                common = (visible.unsqueeze(1) & valid.unsqueeze(0)).float()  # [B,K,C]
                sim = torch.einsum("bcd,kcd->bkc", z, centers)
                n_common = common.sum(-1)
                pair = (sim * common).sum(-1) / n_common.clamp_min(1)
                ok = n_common >= MIN_COMMON
                lse = torch.logsumexp((pair / TEMP).masked_fill(~ok, -1e4), 1)
                pooled.append(TEMP * (lse - torch.log(ok.sum(1).clamp_min(1).float())))
            else:
                centers = entry
                sim = torch.einsum("bcd,kcd->bkc", z, centers)
                v = visible.unsqueeze(1).float()
                pair = (sim * v).sum(-1) / v.sum(-1).clamp_min(1)  # [B,K]
                pooled.append(TEMP * (torch.logsumexp(pair / TEMP, 1) - math.log(centers.shape[0])))
            details.append((pair, sim))
        logit = self.scale.exp().clamp(max=50) * (pooled[1] - pooled[0]) + self.bias
        return logit, details


def to_tensors(part, index, device):
    ids = torch.from_numpy(part["ids"][index].astype(np.int64)).to(device)
    counts = torch.from_numpy(part["counts"][index]).to(device)
    return ids, counts


def build_prototypes(z, labels, k, seed, mask_empty=False):
    bank = []
    for cls in (0, 1):
        x = z[labels == cls]
        if not mask_empty:
            summary = F.normalize(x.mean(1), dim=-1).detach().cpu().numpy()
            assign = KMeans(n_clusters=min(k, len(x)), n_init=3, random_state=seed).fit_predict(summary)
            groups = np.unique(assign)
            bank.append(torch.stack([F.normalize(x[torch.from_numpy(assign == g)].mean(0), dim=-1)
                                     for g in groups]))
            continue
        # hidden categories are zero vectors: average only over observed ones
        observed = (x.norm(dim=-1) > 0).float()  # [N,C]
        summary = x.sum(1) / observed.sum(1, keepdim=True).clamp_min(1)
        summary = F.normalize(summary, dim=-1).detach().cpu().numpy()
        assign = KMeans(n_clusters=min(k, len(x)), n_init=3, random_state=seed).fit_predict(summary)
        centers, valid = [], []
        for g in np.unique(assign):
            member = torch.from_numpy(assign == g)
            n_obs = observed[member].sum(0)  # [C]
            centers.append(F.normalize(x[member].sum(0) / n_obs.clamp_min(1).unsqueeze(-1), dim=-1))
            valid.append(n_obs > 0)
        bank.append((torch.stack(centers), torch.stack(valid)))
    return tuple(bank)


def sample_episode(fam_index, benign, args, rng):
    families = list(fam_index)
    eligible = [f for f in families if len(fam_index[f]) >= 2]
    q_fams = list(rng.choice(eligible, args.query_families, replace=False))
    others = [f for f in families if f not in set(q_fams)]
    if args.mode == "family-out":
        s_fams = list(rng.choice(others, args.support_families, replace=False))
    else:  # same number of support families, but the query families are among them
        s_fams = q_fams + list(rng.choice(others, args.support_families - len(q_fams), replace=False))
    support, query = [], []
    for f in q_fams:
        idx = rng.permutation(fam_index[f])
        n_q = min(args.shots, len(idx) // 2)  # same query size in both modes
        query += list(idx[:n_q])
        if args.mode == "family-in":
            support += list(idx[n_q:n_q + args.shots])
    for f in s_fams:
        if f not in q_fams:
            support += list(rng.permutation(fam_index[f])[:args.shots])
    neg = rng.choice(benign, len(support) + len(query), replace=False)
    support_idx = np.array(support + list(neg[:len(support)]))
    query_idx = np.array(query + list(neg[len(support):]))
    return support_idx, query_idx


@torch.no_grad()
def encode_all(model, part, index, device, batch=512):
    zs = [model.encode(*to_tensors(part, index[i:i + batch], device))[0]
          for i in range(0, len(index), batch)]
    return torch.cat(zs)


@torch.no_grad()
def build_bank(model, train, fam_index, benign, args, device, seed):
    rng = np.random.default_rng(seed)
    pos = np.concatenate([rng.permutation(idx)[:args.bank_per_family] for idx in fam_index.values()])
    neg = rng.choice(benign, min(len(benign), len(pos)), replace=False)
    index = np.concatenate([pos, neg])
    z = encode_all(model, train, index, device)
    labels = torch.from_numpy(train["y"][index])
    return build_prototypes(z, labels, args.prototypes, seed, args.mask_empty)


@torch.no_grad()
def score_all(model, part, bank, device, batch=512):
    out = []
    for i in range(0, len(part["y"]), batch):
        z, visible = model.encode(*to_tensors(part, np.arange(i, min(i + batch, len(part["y"]))), device))
        out.append(model.logits(z, visible, bank)[0].cpu())
    return torch.cat(out).numpy()


def safe_save(obj, path, attempts=10):
    """Write to a temporary file and swap it in. On Windows an antivirus or indexer may hold the
    previous checkpoint open briefly (error 1224), so the swap is retried."""
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    for attempt in range(attempts):
        try:
            os.replace(tmp, path)
            return
        except OSError:
            if attempt == attempts - 1:
                raise
            time.sleep(1 + attempt)


def subsample(part, n, rng, families=None):
    keep = np.arange(len(part["y"]))
    if families is not None:
        keep = keep[(part["y"] == 0) | np.isin(part["family"], families)]
    if n and len(keep) > n:
        keep = np.sort(rng.choice(keep, n, replace=False))
    return {k: v[keep] for k, v in part.items()}


def train(args):
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    rng = np.random.default_rng(args.seed)
    device = torch.device("cpu")
    parts, categories = load_split(args.split, args.split_seed, args.dataset)
    if args.smoke:  # small end-to-end check: few families, few samples
        fams = np.unique(parts["train"]["family"][parts["train"]["y"] == 1])
        chosen = rng.choice(fams, min(60, len(fams)), replace=False)
        parts["train"] = subsample(parts["train"], 6000, rng, chosen)
        parts["val"] = subsample(parts["val"], 3000, rng)
        parts["test"] = subsample(parts["test"], 3000, rng)
    train_part = parts["train"]
    fam_index = defaultdict(list)
    for i in np.flatnonzero(train_part["y"] == 1):
        fam_index[train_part["family"][i]].append(i)
    fam_index = {f: np.array(v) for f, v in fam_index.items()}
    benign = np.flatnonzero(train_part["y"] == 0)
    print(f"train: {len(fam_index)} families, {sum(map(len, fam_index.values()))} ransomware, "
          f"{len(benign)} benign | val {len(parts['val']['y'])} | test {len(parts['test']['y'])}", flush=True)

    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    model = Detector(len(categories), args.width, head=args.head, mask_empty=args.mask_empty).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs * args.episodes)
    best, history = -1.0, []
    for epoch in range(1, args.epochs + 1):
        model.train()
        t0, losses = time.time(), []
        for _ in range(args.episodes):
            s_idx, q_idx = sample_episode(fam_index, benign, args, rng)
            if args.head == "linear":  # same data per step: support + query
                q_idx = np.concatenate([s_idx, q_idx])
                bank = None
            else:
                z_s, _ = model.encode(*to_tensors(train_part, s_idx, device))
                bank = build_prototypes(z_s, torch.from_numpy(train_part["y"][s_idx]),
                                        args.prototypes, int(rng.integers(2**31)), args.mask_empty)
            z_q, visible = model.encode(*to_tensors(train_part, q_idx, device))
            logit, _ = model.logits(z_q, visible, bank)
            target = torch.from_numpy(train_part["y"][q_idx]).float()
            loss = F.binary_cross_entropy_with_logits(logit, target)
            pos, neg = logit[target == 1], logit[target == 0]
            if args.rank_weight > 0 and len(pos) and len(neg):
                hard = neg.topk(min(args.hard_negatives, len(neg))).values
                loss = loss + args.rank_weight * F.relu(args.margin - pos[:, None] + hard[None]).mean()
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            schedule.step()
            losses.append(float(loss.detach()))
        train_time = time.time() - t0

        model.eval()
        t0 = time.time()
        bank = None if args.head == "linear" else build_bank(model, train_part, fam_index, benign,
                                                              args, device, args.seed)
        val_scores = score_all(model, parts["val"], bank, device)
        thr = threshold_at_fpr(val_scores, parts["val"]["y"], args.fpr)
        val, _ = evaluate(parts["val"]["y"], val_scores, parts["val"]["family"], thr, args.fpr,
                          n_boot=200, seed=args.seed)
        record = {"epoch": epoch, "loss": float(np.mean(losses)), "val_family_macro_recall":
                  val["family_macro_recall"], "val_sample_recall": val["sample_recall"],
                  "val_auroc": val["auroc"], "train_s": round(train_time, 1),
                  "eval_s": round(time.time() - t0, 1)}
        history.append(record)
        print(json.dumps(record), flush=True)
        if val["family_macro_recall"] > best:
            best = val["family_macro_recall"]
            safe_save({"model": model.state_dict(), "bank": bank, "threshold": thr, "epoch": epoch,
                       "args": {k: str(v) for k, v in vars(args).items()}, "categories": categories},
                      out / "model.pt")

    checkpoint = torch.load(out / "model.pt", weights_only=False)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    bank = checkpoint["bank"]
    val_scores = score_all(model, parts["val"], bank, device)
    test_scores = score_all(model, parts["test"], bank, device)
    result = run_protocol({"y": parts["val"]["y"], "scores": val_scores, "family": parts["val"]["family"]},
                          {"y": parts["test"]["y"], "scores": test_scores, "family": parts["test"]["family"]},
                          target_fpr=args.fpr, seed=args.seed)
    result.update(best_epoch=checkpoint["epoch"], history=history,
                  config={k: str(v) for k, v in vars(args).items()})
    (out / "results.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    np.savez_compressed(out / "scores.npz", val=val_scores, test=test_scores,
                        y_val=parts["val"]["y"], y_test=parts["test"]["y"],
                        fam_val=parts["val"]["family"], fam_test=parts["test"]["family"],
                        sha_test=parts["test"]["sha256"])
    t = result["test"]
    print(f"TEST best_epoch={checkpoint['epoch']} family_macro_recall={t['family_macro_recall']:.3f} "
          f"{t['family_macro_recall_ci']} sample_recall={t['sample_recall']:.3f} fpr={t['fpr']:.4f} "
          f"auroc={t['auroc']:.4f}", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--split", default="exe_allfam")
    p.add_argument("--split-seed", type=int, default=0)
    p.add_argument("--dataset", default="dataset", help="token tensor file stem in data_new/zeroday")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--head", choices=("proto", "linear"), default="proto")
    p.add_argument("--mode", choices=("family-out", "family-in"), default="family-out")
    p.add_argument("--smoke", action="store_true", help="small subset end-to-end check")
    p.add_argument("--mask-empty", action="store_true",
                   help="guideline: hide 0-event categories and match only on common observed categories")
    for name, default in dict(epochs=15, episodes=60, shots=8, support_families=24, query_families=8,
                              prototypes=8, bank_per_family=32, width=64, hard_negatives=8,
                              seed=0, threads=4).items():
        p.add_argument("--" + name.replace("_", "-"), type=int, default=default)
    for name, default in dict(lr=1e-3, fpr=0.01, margin=1.0, rank_weight=0.25).items():
        p.add_argument("--" + name.replace("_", "-"), type=float, default=default)
    args = p.parse_args()
    if args.query_families >= args.support_families:
        p.error("--query-families must be smaller than --support-families")
    train(args)


if __name__ == "__main__":
    main()
