"""Decide which RanDS family labels count as verified ransomware (step 2 of verification).

Input: data_new/zeroday/family_verification.csv (from verify_families.py).
A label is VERIFIED when at least one public catalogue lists it as ransomware and nothing points
to another malware type. The rules are applied in this order:

  R1 generic word      AV/heuristic or common-word labels (Blocker, Locker, Black, ...) -> rejected
  R2 other type        draft taxonomy marks a documented non-ransomware type (stealer, RAT,
                       banking trojan, C2 framework, wiper, ...) -> rejected, even if a catalogue
                       has a ransomware entry with the same name
  R3 catalogue         draft says ransomware and the label is a MISP ransomware name (match), the
                       name of a Malpedia ransomware family (malpedia_only) or a shortened form of
                       a MISP ransomware name (alias, e.g. Basta -> BlackBasta) -> verified
  R4 ambiguous         catalogue evidence exists but the name is ambiguous (draft uncertain/generic,
                       or also a non-ransomware Malpedia family): verified only if the family's
                       sandbox reports show ransomware behaviour (shadow-copy/backup deletion or a
                       ransom-note file) in at least half of its samples
  R5 no evidence       no catalogue entry -> rejected (OVERRIDES lists the few documented exceptions)

Output: data_new/zeroday/verified_families.csv (family, samples, verified, rule, evidence)
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
ZD = ROOT / "data_new" / "zeroday"
BEHAVIOUR_MIN = 0.5

GENERIC = {"Blocker", "Disabler", "Rogue", "Black", "Killer", "Protect", "Locker", "Crypter", "Crypted",
           "Tear", "Cartel", "Angel", "Corona", "Prince", "Scatter", "Atom", "Aura", "Lamer", "Yakes",
           "Poison", "Patcher", "Rents", "Witch", "Invader", "ScreenLocker", "COBRA", "Razy"}
# explicit decisions where the rules above have no evidence to work with
OVERRIDES = {"DopplePaymer": (True, "spelling variant of MISP 'DoppelPaymer'")}


def decide(r):
    if r.family in OVERRIDES:
        ok, why = OVERRIDES[r.family]
        return ok, "override", why
    if r.family in GENERIC:
        return False, "R1 generic word", "label is a generic/heuristic name"
    if r.draft_category == "non_ransomware":
        return False, "R2 other type", f"documented non-ransomware type ({r.note})" if isinstance(r.note, str) else "documented non-ransomware type"
    evidence = "; ".join(str(x) for x in (r.misp, r.malpedia_ransomware, r.misp_prefix, r.misp_synonym_of)
                         if isinstance(x, str) and x)
    if r.status == "no_match":
        return False, "R5 no evidence", "not in MISP ransomware galaxy or Malpedia"
    ambiguous = r.draft_category in ("uncertain", "generic") or r.status == "collision"
    if not ambiguous:
        return True, "R3 catalogue", f"{r.status}: {evidence}"
    rate = r.behaviour_rate if pd.notna(r.behaviour_rate) else 0.0
    if rate >= BEHAVIOUR_MIN:
        return True, "R4 ambiguous, behaviour", f"{r.status}: {evidence}; ransomware behaviour in {rate:.0%} of samples"
    return False, "R4 ambiguous, no behaviour", f"{r.status}: {evidence}; ransomware behaviour in {rate:.0%} of samples"


def main():
    v = pd.read_csv(ZD / "family_verification.csv")
    tax = pd.read_csv(Path(__file__).resolve().parent / "family_taxonomy.csv")[["family", "note"]]
    v = v.merge(tax, on="family", how="left")
    out = v.apply(lambda r: pd.Series(decide(r), index=["verified", "rule", "evidence"]), axis=1)
    res = pd.concat([v[["family", "samples", "draft_category", "status", "behaviour_rate"]], out], axis=1)
    res.to_csv(ZD / "verified_families.csv", index=False)
    print(res.groupby(["verified", "rule"]).agg(families=("family", "size"), samples=("samples", "sum")))
    ok = res[res.verified]
    print(f"verified: {len(ok)} families, {ok.samples.sum()} samples "
          f"({(ok.samples >= 10).sum()} families with >= 10 samples)")


if __name__ == "__main__":
    main()
