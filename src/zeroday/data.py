"""Load the compact zero-day dataset together with one split file."""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data_new" / "zeroday"


def load_split(name="exe_allfam", seed=0, dataset="dataset"):
    """Return {"train"|"val"|"test": {"ids", "counts", "y", "family", "sha256", "year"}} and
    the category names. `name` is one of all_allfam, exe_allfam, all_rw, exe_rw. `dataset` selects
    the token tensor (dataset = 128 tokens, numbers kept; dataset_t64num = guideline setting)."""
    data = np.load(OUT / f"{dataset}.npz")
    ids, counts = data["ids"], data["counts"]
    split = pd.read_csv(OUT / "splits" / f"{name}_s{seed}.csv", keep_default_na=False)
    parts = {}
    for part in ("train", "val", "test"):
        rows = split[split.split == part]
        index = rows["row"].to_numpy()
        parts[part] = {
            "ids": ids[index], "counts": counts[index],
            "y": rows["label"].to_numpy(np.int64),
            "family": rows["family"].to_numpy(), "sha256": rows["sha256"].to_numpy(),
            "year": rows["year"].to_numpy(),
        }
    return parts, [str(c) for c in data["categories"]]


if __name__ == "__main__":
    parts, categories = load_split()
    for name, part in parts.items():
        print(name, part["ids"].shape, "ransomware", int(part["y"].sum()),
              "families", len(set(part["family"][part["y"] == 1])))
    print(categories)
