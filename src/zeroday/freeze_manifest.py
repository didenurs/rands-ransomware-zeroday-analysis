"""Experiment freeze: list every result file the thesis and the platform read, with its SHA-256,
so a later change to any of them can be detected (python src/zeroday/freeze_manifest.py --check).

Output: experiments/zeroday/FREEZE.md and experiments/zeroday/freeze_sha256.json
"""
import hashlib
import json
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EXP = ROOT / "experiments" / "zeroday"
ZD = ROOT / "data_new" / "zeroday"
SEEDS = (0, 1, 2)
DEEP = ["vrw_guide_t64num_k4", "vrw_guide_t64num_k4_in", "vrw_guide_t64num_k4_norank", "vrw_guide_t64num_linear",
        "guide_t64num_k4", "guide_t64num_k4_in", "guide_t64num_k4_norank", "guide_t64num_linear", "guide_t64num_k4_mask"]


def files():
    groups = {
        "Data selection and splits": [ZD / "verified_families.csv", ZD / "family_verification.csv",
                                      ZD / "sources" / "misp_galaxy_ransomware_2026-12-02.json",
                                      ZD / "sources" / "malpedia_families_2026-12-02.json"]
                                     + [ZD / "splits" / f"{s}_s{k}.csv" for s in ("exe_vrw", "exe_allfam") for k in SEEDS],
        "TF-IDF baselines": [EXP / "baselines" / f"{s}_s{k}{x}" for s in ("exe_vrw", "exe_allfam") for k in SEEDS
                             for x in (".json", "_scores.npz")],
        "Deep models": [EXP / "proto" / f"{r}_s{k}" / f for r in DEEP for k in SEEDS
                        for f in ("model.pt", "results.json", "scores.npz")],
        "Ensembles and checks": sorted((EXP / "ensemble").glob("exe_vrw_*")) + sorted((EXP / "ensemble").glob("exe_allfam_guide*"))
                                + sorted((EXP / "confusion").glob("*.csv")) + sorted((EXP / "telemetry").glob("*")),
        "XAI": sorted((EXP / "xai" / "vrw_guide_t64num_k4").glob("*")),
        "Requirements": sorted((EXP / "requirements").glob("*")),
        "Platform": sorted((EXP / "platform").glob("*.*")) + sorted((ROOT / "demo_samples" / "zeroday").glob("*")),
    }
    return {g: [p for p in v if p.is_file()] for g, v in groups.items()}


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main():
    rel = lambda p: p.relative_to(ROOT).as_posix()
    if "--check" in sys.argv:
        saved = json.loads((EXP / "freeze_sha256.json").read_text())
        changed = [k for k, v in saved["files"].items() if not (ROOT / k).exists() or sha(ROOT / k) != v]
        print(f"{len(saved['files'])} frozen files, changed or missing: {changed or 'none'}")
        return
    groups = files()
    table = {rel(p): sha(p) for ps in groups.values() for p in ps}
    (EXP / "freeze_sha256.json").write_text(json.dumps({"date": str(date.today()), "files": table}, indent=1))
    md = [f"# Experiment freeze ({date.today()})", "",
          "No experiment is re-run after this point. Every number in the thesis tables and the platform comes from",
          "the files below; `python src/zeroday/freeze_manifest.py --check` reports any that changed.", ""]
    for g, ps in groups.items():
        md += [f"## {g} ({len(ps)} files)", ""] + [f"- `{rel(p)}` `{table[rel(p)][:12]}`" for p in ps] + [""]
    (EXP / "FREEZE.md").write_text("\n".join(md), encoding="utf-8")
    print({g: len(ps) for g, ps in groups.items()}, "total", len(table))


if __name__ == "__main__":
    main()
