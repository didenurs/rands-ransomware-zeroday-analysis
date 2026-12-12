"""Build the compact model input for the zero-day detector from the RanDS token cache.

Input : data_new/tokens_cache.parquet  (one string per sample, entries "PREFIX:value")
        data_new/Ransomware.csv, data_new/Benign.csv (metadata)
Output: data_new/zeroday/dataset.npz  ids    uint16 [N, C, T]  hashed word ids (0 = padding)
                                      counts int32  [N, C]     number of entries per category
        data_new/zeroday/meta.parquet sha256, label, family, ext, year, content_hash, row

Differences from the starter code (rands.py):
  * Category names come from the real RanDS keys (created_process, killed_process,
    processes_tree); the starter's names silently masked these three categories.
  * Instead of the first T word tokens of a category, the first T *distinct* tokens are
    kept, so repeated path prefixes (c:\\users\\<user>\\...) no longer consume the budget.
  * Hashing uses crc32 into a 65,535-id space (uint16) instead of blake2b into 8,191.
  * RanDS reports always contain every key, so the "missing vs empty" mask is not used:
    an empty category has count 0 and no tokens.
"""
import argparse
import hashlib
import re
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data_new"
OUT = DATA / "zeroday"

# Order fixes the category axis of the tensor; prefixes match src/tokenizer.py.
CATEGORIES = (
    ("accessed_files", "FILE_ACC"), ("created_files", "FILE_CRE"),
    ("deleted_files", "FILE_DEL"), ("changed_files", "FILE_CHG"),
    ("accessed_registry_keys", "REG_ACC"), ("created_registry_keys", "REG_CRE"),
    ("network_traffic_ips", "NET_IP"), ("network_dns_lookups", "DNS"),
    ("created_process", "PROC_CRE"), ("killed_process", "PROC_KIL"),
    ("processes_tree", "PROC_TREE"), ("accessed_mutexes", "MUTEX_ACC"),
    ("created_mutexes", "MUTEX_CRE"), ("loaded_modules", "MOD"),
    ("executed_commands", "CMD"), ("critical_api_calls", "API"),
)
PREFIX_INDEX = {prefix: i for i, (_, prefix) in enumerate(CATEGORIES)}
CATEGORY_NAMES = [name for name, _ in CATEGORIES]
# Placeholders from src/tokenizer.py (<guid>, <hex>, <num>, <user>, ...), words, short numbers
# (ports, version parts). Longer numbers were already replaced with <num> in the cache.
WORD = re.compile(r"<[a-z]+>|[a-z][a-z0-9]{1,31}|[0-9]{1,4}")
VOCAB = 65536  # ids 1..65535 fit in uint16


def _hash(word, cache):
    value = cache.get(word)
    if value is None:
        value = 1 + zlib.crc32(word.encode()) % (VOCAB - 1)
        cache[word] = value
    return value


NUMBER = re.compile(r"[0-9]{1,4}")


def encode_one(text, limit, cache, numbers="keep"):
    ids = np.zeros((len(CATEGORIES), limit), dtype=np.uint16)
    counts = np.zeros(len(CATEGORIES), dtype=np.int32)
    seen = [dict() for _ in CATEGORIES]  # dict keeps first-appearance order
    for entry in text.split(" ") if text else ():
        prefix, _, value = entry.partition(":")
        c = PREFIX_INDEX.get(prefix)
        if c is None:
            continue
        counts[c] += 1
        bucket = seen[c]
        if len(bucket) >= limit:
            continue
        for word in WORD.findall(value):
            if numbers == "num" and NUMBER.fullmatch(word):
                word = "<num>"  # guideline: every numeric part is represented by NUM
            if word not in bucket:
                bucket[word] = None
                if len(bucket) >= limit:
                    break
    for c, bucket in enumerate(seen):
        for j, word in enumerate(bucket):
            ids[c, j] = _hash(word, cache)
    return ids, counts


def encode_chunk(args):
    texts, limit, numbers = args
    cache = {}
    ids = np.zeros((len(texts), len(CATEGORIES), limit), dtype=np.uint16)
    counts = np.zeros((len(texts), len(CATEGORIES)), dtype=np.int32)
    digests = []
    for i, text in enumerate(texts):
        ids[i], counts[i] = encode_one(text, limit, cache, numbers)
        digests.append(hashlib.md5(text.encode("utf-8", "replace")).hexdigest())
    return ids, counts, digests


def load_metadata():
    ran = pd.read_csv(DATA / "Ransomware.csv")
    ben = pd.read_csv(DATA / "Benign.csv")
    # Ransomware.csv columns are shifted: the family name sits in "Entropy".
    ran = pd.DataFrame({"sha256": ran["SHA256"], "label": 1, "family": ran["Entropy"].astype(str),
                        "ext": ran["File extension"], "year": ran["Year"]})
    ben = pd.DataFrame({"sha256": ben["SHA256"], "label": 0, "family": "",
                        "ext": ben["File extension"], "year": ben["Year"]})
    meta = pd.concat([ran, ben], ignore_index=True)
    meta["sha256"] = meta["sha256"].str.lower()
    if meta["sha256"].duplicated().any():
        raise SystemExit("Duplicate SHA256 across metadata files")
    return meta


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--tokens", type=int, default=64, help="distinct tokens kept per category")
    parser.add_argument("--numbers", choices=("keep", "num"), default="keep",
                        help="keep: 1-4 digit numbers stay tokens (ports, versions); "
                             "num: every number becomes <num> as in the guideline")
    parser.add_argument("--name", default="dataset",
                        help="output file stem, e.g. dataset_t64num for the guideline variant")
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--limit-rows", type=int, default=0, help="debug: only the first N rows")
    args = parser.parse_args()

    meta = load_metadata()
    cache = pd.read_parquet(DATA / "tokens_cache.parquet")
    cache["SHA256"] = cache["SHA256"].str.lower()
    if args.limit_rows:
        cache = cache.head(args.limit_rows)
    meta = meta.merge(cache, left_on="sha256", right_on="SHA256", how="inner").drop(columns="SHA256")
    texts = meta.pop("Tokens").fillna("").tolist()
    print(f"samples={len(texts)} ransomware={int(meta.label.sum())} benign={int((meta.label == 0).sum())}")

    step = 2000
    jobs = [(texts[i:i + step], args.tokens, args.numbers) for i in range(0, len(texts), step)]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        parts = list(pool.map(encode_chunk, jobs))
    ids = np.concatenate([p[0] for p in parts])
    counts = np.concatenate([p[1] for p in parts])
    meta["content_hash"] = [d for p in parts for d in p[2]]
    meta["row"] = np.arange(len(meta))

    OUT.mkdir(parents=True, exist_ok=True)
    suffix = f"_debug{args.limit_rows}" if args.limit_rows else ""
    np.savez(OUT / f"{args.name}{suffix}.npz", ids=ids, counts=counts,
             categories=np.array(CATEGORY_NAMES), tokens=args.tokens)
    if args.name == "dataset":
        meta.to_parquet(OUT / f"meta{suffix}.parquet", index=False)
    else:  # variants must line up row by row with the main metadata used by the splits
        main_meta = pd.read_parquet(OUT / f"meta{suffix}.parquet")
        assert (main_meta["sha256"].to_numpy() == meta["sha256"].to_numpy()).all()

    filled = (ids > 0).sum(-1)
    print("per-category: median entries / median distinct tokens kept / % samples non-empty")
    for c, name in enumerate(CATEGORY_NAMES):
        print(f"  {name:24s} {np.median(counts[:, c]):7.0f} {np.median(filled[:, c]):5.0f} "
              f"{100 * (counts[:, c] > 0).mean():6.1f}%")
    print(f"truncated categories (>= {args.tokens} distinct tokens): "
          f"{100 * (filled == args.tokens).mean():.1f}% of (sample, category) pairs")
    print(f"saved {OUT / f'{args.name}{suffix}.npz'}  shape={ids.shape}")


if __name__ == "__main__":
    main()
