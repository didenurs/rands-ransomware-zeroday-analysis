"""Check RanDS ransomware family labels against public ransomware catalogues (step 1 of verification).

Sources (snapshots saved in data_new/zeroday/sources/, downloaded 2026-12-02):
  * MISP galaxy "ransomware" cluster (github.com/MISP/misp-galaxy, clusters/ransomware.json):
    ransomware names and synonyms.
  * Malpedia family list (malpedia.caad.fkie.fraunhofer.de/api/get/families): malware families
    with aliases and a description; a Malpedia family counts as ransomware when its description
    mentions "ransom".

For every label that RanDS gives to ransomware samples:
  * name matching after normalisation (lower case, letters/digits only); catalogue names are also
    tried without the words "ransomware"/"ransom"/"locker" in their name (e.g. "STOP Ransomware");
  * collision check: the same name also used by a Malpedia family that is NOT ransomware
    (e.g. "Loki": LokiLocker ransomware vs. LokiBot/Loki PWS stealer);
  * behavioural support from the sandbox reports: share of the family's samples that delete
    shadow copies / backups or create a ransom-note-like file (supporting evidence only).

Automatic status:
  match           found in a ransomware source, no non-ransomware collision
  collision       found in a ransomware source and also as a non-ransomware family -> manual
  no_match        not found in any ransomware source -> manual review (>= MANUAL_MIN samples)
                  or excluded (smaller families)
Manual decisions are added in data_new/zeroday/family_manual_review.csv (family, decision, source, note).

Output: data_new/zeroday/family_verification.csv
"""
import json
import re
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data_new"
SRC = DATA / "zeroday" / "sources"
MANUAL_MIN = 10
STOP_WORDS = re.compile(r"\b(ransomware|ransom|locker)\b", re.I)

SHADOW = r"(?:vssadmin[^ ]*delete|shadowcopy[^ ]*delete|wbadmin[^ ]*delete|bcdedit[^ ]*recoveryenabled|delete[^ ]*shadows)"
NOTE = r"FILE_CRE:[^ ]*(?:readme|read_me|decrypt|how_to|howto|restore|recover|ransom|instruction|!!!)[^ \\]*\.(?:txt|hta|html?)\b"


def norm(name):
    return re.sub(r"[^a-z0-9]", "", name.lower())


def variants(name):
    out = {norm(name)}
    stripped = norm(STOP_WORDS.sub(" ", name))
    if len(stripped) >= 3:
        out.add(stripped)
    return out


def load_sources():
    misp = json.load(open(SRC / "misp_galaxy_ransomware_2026-12-02.json", encoding="utf-8"))
    misp_names, misp_syn = {}, {}
    for v in misp["values"]:
        for key in variants(v["value"]):
            misp_names.setdefault(key, set()).add(v["value"])
        for n in v.get("meta", {}).get("synonyms", []):
            for key in variants(n):
                misp_syn.setdefault(key, set()).add(v["value"])
    mal = json.load(open(SRC / "malpedia_families_2026-12-02.json", encoding="utf-8"))
    mal_rw, mal_other = {}, {}
    for fid, v in mal.items():
        if not fid.startswith("win."):
            continue  # RanDS samples are Windows PE files
        desc = (v.get("description") or "").strip().lower()
        # a Malpedia family is "other" only if it has a description that never mentions ransom;
        # empty descriptions (e.g. win.lockbit) are not evidence either way
        if "ransom" in desc or "ransom" in fid or "locker" in fid:
            target = mal_rw
        elif desc:
            target = mal_other
        else:
            continue
        for n in [v.get("common_name", "")] + v.get("alt_names", []):
            if n:
                for key in variants(n):
                    target.setdefault(key, set()).add(fid)
    return misp_names, misp_syn, mal_rw, mal_other


def behaviour_support():
    meta = pd.read_parquet(DATA / "zeroday" / "meta.parquet")
    meta = meta[meta.label == 1][["sha256", "family"]]
    tokens = pq.read_table(DATA / "tokens_cache.parquet").to_pandas()
    tokens["sha256"] = tokens.SHA256.str.lower()
    d = meta.merge(tokens[["sha256", "Tokens"]], on="sha256")
    text = d.Tokens.fillna("")
    d["shadow"] = text.str.contains(SHADOW, case=False, regex=True)
    d["note"] = text.str.contains(NOTE, case=False, regex=True)
    d["any"] = d.shadow | d.note
    return d.groupby("family")[["shadow", "note", "any"]].mean()


def main():
    misp_names, misp_syn, mal_rw, mal_other = load_sources()
    tax = pd.read_csv(Path(__file__).resolve().parent / "family_taxonomy.csv")
    support = behaviour_support()
    rows = []
    for r in tax.itertuples():
        key = norm(r.family)
        misp = sorted(misp_names.get(key, set()))
        syn = sorted(misp_syn.get(key, set()))
        rw = sorted(mal_rw.get(key, set()))
        other = sorted(mal_other.get(key, set()))
        # RanDS labels are often shortened AV names ("Basta" -> BlackBasta, "Cryak" -> Cryakl)
        prefix = sorted({v for k, vs in misp_names.items() if len(key) >= 4 and k != key
                         and (k.startswith(key) or k.endswith(key)) for v in vs})
        if misp and not other:
            status = "match"            # primary MISP ransomware name, no conflicting family
        elif (misp or rw) and other:
            status = "collision"        # also the name of a non-ransomware family
        elif rw:
            status = "malpedia_only"    # Malpedia description mentions ransom(ware): manual check
        elif syn or prefix:
            status = "alias"            # only a synonym or a shortened name: manual check
        else:
            status = "no_match"
        s = support.loc[r.family] if r.family in support.index else None
        rows.append({"family": r.family, "samples": r.samples, "draft_category": r.category,
                     "status": status, "misp": "; ".join(misp[:3]), "misp_synonym_of": "; ".join(syn[:3]),
                     "misp_prefix": "; ".join(prefix[:3]), "malpedia_ransomware": "; ".join(rw),
                     "malpedia_other": "; ".join(other),
                     "shadow_delete_rate": None if s is None else round(float(s.shadow), 3),
                     "ransom_note_rate": None if s is None else round(float(s.note), 3),
                     "behaviour_rate": None if s is None else round(float(s["any"]), 3)})
    out = pd.DataFrame(rows).sort_values("samples", ascending=False)
    out.to_csv(DATA / "zeroday" / "family_verification.csv", index=False)
    print(pd.crosstab(out.draft_category, out.status, margins=True))
    print(pd.crosstab(out.draft_category, out.status, values=out.samples, aggfunc="sum", margins=True).fillna(0).astype(int))
    print("behaviour rate by status (median):")
    print(out.groupby("status").behaviour_rate.median())


if __name__ == "__main__":
    main()
