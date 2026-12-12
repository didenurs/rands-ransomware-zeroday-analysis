"""NFR5 end to end: time from the bytes of an uploaded JSON report to the full result shown by the
platform (tokens, model input, prototype score and decision, 16-category explanation, LinearSVM and
ensemble scores). Uses the same ZeroDayScorer the web app calls.

Random test reports of the platform split (exe_vrw, seed 0) are read from the RanDS zip; reading
the zip is not timed (in the platform the file arrives through the upload widget). Every live score
is also compared with the saved experiment score, which checks the whole live path on many reports.

Output: experiments/zeroday/requirements/nfr5_end_to_end.json and .md
"""
import json
import platform
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
from config import ZIP_PASSWORD, ZIP_PATH  # noqa: E402
from inference import ZeroDayScorer  # noqa: E402

ROOT = HERE.parents[1]
EXP = ROOT / "experiments" / "zeroday"
OUT = EXP / "requirements"


def main(n=200):
    t0 = time.perf_counter()
    scorer = ZeroDayScorer()
    load_s = time.perf_counter() - t0
    cal = scorer.cal
    split = pd.read_csv(ROOT / "data_new" / "zeroday" / "splits" / f"{cal['split']}_s{cal['split_seed']}.csv",
                        keep_default_na=False)
    test = split[split.split == "test"].reset_index(drop=True)
    saved_p = np.load(EXP / "proto" / f"{cal['run']}_s{cal['split_seed']}" / "scores.npz")["test"]
    saved_s = np.load(EXP / "baselines" / f"{cal['split']}_s{cal['split_seed']}_scores.npz")["LinearSVM_test"]
    idx = np.random.default_rng(0).choice(len(test), n, replace=False)
    scorer.score(b"{}")  # warm-up (first call allocates)
    rows = []
    with zipfile.ZipFile(ZIP_PATH) as z:
        for i in idx:
            sha = test.sha256[i]
            raw = z.read(f"dataset/{sha[:2]}/{sha}.json", pwd=ZIP_PASSWORD)
            t0 = time.perf_counter()
            res = scorer.score(raw)
            wall = 1000 * (time.perf_counter() - t0)
            rows.append({"bytes": len(raw), "events": int(res["counts"].sum()), "wall_ms": wall,
                         **res["timing_ms"], "proto_diff": abs(res["proto"]["logit"] - saved_p[i]),
                         "svm_diff": abs(res["svm"]["score"] - saved_s[i])})
    df = pd.DataFrame(rows)
    stat = lambda c: {"median": round(float(df[c].median()), 1), "p95": round(float(df[c].quantile(0.95)), 1),
                      "max": round(float(df[c].max()), 1)}
    res = {"reports": n, "model_load_s": round(load_s, 2), "threads": 4, "cpu": "13th Gen Intel Core i7-1355U",
           "python": platform.python_version(),
           "report_size_kb": {k: round(v / 1024, 1) for k, v in stat("bytes").items()},
           "events_per_report": stat("events"),
           "end_to_end_ms": stat("wall_ms"),
           "parse_ms": stat("parse_ms"), "model_and_explanation_ms": stat("model_ms"), "baseline_ms": stat("baseline_ms"),
           "share_within_1s": round(float((df.wall_ms <= 1000).mean()), 4),
           "max_abs_diff_vs_saved": {"prototype_logit": float(df.proto_diff.max()), "linearsvm": float(df.svm_diff.max())}}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "nfr5_end_to_end.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    md = ["# NFR5 end-to-end response time", "",
          f"{n} random test reports ({cal['split']}, seed {cal['split_seed']}), one at a time, CPU only, 4 threads.",
          f"Model loading once at start-up: {res['model_load_s']} s (cached by the web app).", "",
          "| Step | Median ms | 95th pct ms | Max ms |", "|---|---|---|---|"]
    for name, key in (("Read JSON, tokens, model input", "parse_ms"),
                      ("Prototype score + 16-category explanation", "model_and_explanation_ms"),
                      ("TF-IDF + LinearSVM + ensemble", "baseline_ms"), ("**End to end**", "end_to_end_ms")):
        v = res[key]
        md.append(f"| {name} | {v['median']} | {v['p95']} | {v['max']} |")
    md += ["", f"- Reports analysed within 1 s: {100 * res['share_within_1s']:.1f}%",
           f"- Report size (KB): {res['report_size_kb']}; events per report: {res['events_per_report']}",
           f"- Live scores vs saved experiment scores, max abs difference: {res['max_abs_diff_vs_saved']}"]
    (OUT / "nfr5_end_to_end.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
