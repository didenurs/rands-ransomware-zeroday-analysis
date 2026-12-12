"""Write a DRAFT taxonomy of RanDS family labels to family_taxonomy.csv.

Categories:
  ransomware      known ransomware / ransom-locker family
  non_ransomware  stealer, RAT, banking trojan, loader, wiper, tool, adware ...
  generic         AV heuristic / packer / generic detection name, not a family
  uncertain       name is ambiguous or unknown; excluded from ransomware-only mode

This list was drafted from public threat-intel naming knowledge and MUST be
reviewed before results based on it are reported. Labels not listed in the
non-ransomware/generic/uncertain sets default to "ransomware".
"""
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]

NON_RANSOMWARE = {
    # stealers
    "Loki": "stealer", "Lumma": "stealer", "Vidar": "stealer", "RedLineStealer": "stealer",
    "MarsStealer": "stealer", "Predator": "stealer", "kPot": "stealer", "Pony": "stealer",
    "Hawkeye": "stealer", "Magania": "game-stealer", "Lineage": "game-stealer",
    # RATs
    "Bladabindi": "RAT (njRAT)", "NJRat": "RAT", "AsyncRAT": "RAT", "XWorm": "RAT",
    "Quasar": "RAT", "Nanobot": "RAT (NanoCore)", "Poison": "RAT (PoisonIvy)",
    "DarkKomet": "RAT", "GravityRAT": "RAT", "Crimson": "RAT",
    # banking trojans, loaders, bots
    "TrickBot": "banking trojan", "Dridex": "banking trojan", "Ramnit": "banking trojan/worm",
    "ZLoader": "banking trojan", "Dyre": "banking trojan", "Carbanak": "banking/APT",
    "BlackMoon": "banking trojan", "Buhtrap": "banking/APT", "Nymaim": "downloader",
    "Bazar": "loader", "BazarLoader": "loader", "Smoke": "loader", "Pikabot": "loader",
    "Donut": "loader", "Godzilla": "loader", "TrueBot": "loader", "SystemBC": "proxy bot",
    "Kovter": "click-fraud", "Zeroaccess": "rootkit bot", "Alureon": "rootkit",
    "Pitou": "rootkit", "Miuref": "trojan", "Poweliks": "fileless click-fraud",
    "Instabot": "bot",
    # viruses / worms
    "Sality": "file infector", "MyDoom": "worm",
    # tools, adware, scams, jokes
    "AdLoad": "adware", "Mimikatz": "hacktool", "Meterpreter": "C2", "Havoc": "C2",
    "Splinter": "C2", "Exmatter": "exfil tool", "DefenderControl": "tool",
    "AvKill": "AV killer", "FakeSupport": "tech-support scam", "BadJoke": "joke",
    # wipers / destructive (ransom-like but not ransomware)
    "KillMBR": "wiper", "DiskWriter": "MBR overwriter", "HermeticWiper": "wiper",
    "KillDisk": "wiper", "DoubleZero": "wiper", "WhisperGate": "wiper",
    "Azov": "wiper posing as ransomware",
}

GENERIC = [
    "MSIL", "MSILHeracles", "MSILMamut", "ConvAgent", "Disabler", "Jalapeno", "Fragtor",
    "Razy", "Blocker", "EEIA", "EEGO", "Symmi", "Mardom", "Marte", "Marsilia", "Vebzenpak",
    "Genie", "Vilsel", "Brresmon", "Ursu", "Gen2", "IMPS", "CryptInject", "FlyStudio",
    "Lamer", "Delshad", "HLLP", "Alien", "Rogue", "Dnoper", "Yakes", "Patcher", "Possible",
    "Zombie", "Rents", "Kangar", "Ajef", "Genasom", "Giant", "Malex", "Skeeyah", "Diop",
    "HTOT", "Killer", "Crypter", "Protect", "Poaz", "Gaqq", "Gatq", "ECMC", "Krypter",
    "Obfuscate", "Crypted", "Shopper", "Vaggen", "Lazarus", "Locker", "ScreenLocker",
    "Black", "Veil",
]

UNCERTAIN = [
    "Discord", "Aurora", "Gorgon", "DoTheTuk", "Magni", "Mira", "Invader", "Kraken",
    "Hydra", "Atom", "Scatter", "Maria", "Angel", "Creepy", "Shark", "Morpheus", "Witch",
    "Comet", "Sneaky", "Noko", "Gash", "Rector", "Clinix", "Bagli", "Slam", "Panda",
    "Osiris", "Chameleon", "Nemesis", "Mystic", "Natas", "Zudochka", "COBRA", "CashCrypt",
    "BadNews", "BruteForce", "Epsilon", "BlackOut", "Nitrogen", "Brook", "Azero",
    "Gendarmerie", "CloudSword", "Erica", "DoubleFace", "CrypShed", "DCRTR", "Aura",
    "Amber", "Bandit", "Nitro", "Enigma", "PennyWise", "Cylance", "Mole",
]


def main():
    families = pd.read_csv(ROOT / "data_new" / "Ransomware.csv")["Entropy"].astype(str)
    counts = families.value_counts()
    rows = []
    for name, n in counts.items():
        if name in NON_RANSOMWARE:
            category, note = "non_ransomware", NON_RANSOMWARE[name]
        elif name in GENERIC:
            category, note = "generic", "AV generic/heuristic name"
        elif name in UNCERTAIN:
            category, note = "uncertain", ""
        else:
            category, note = "ransomware", ""
        rows.append({"family": name, "samples": int(n), "category": category, "note": note})
    unknown = (set(NON_RANSOMWARE) | set(GENERIC) | set(UNCERTAIN)) - set(counts.index)
    if unknown:
        raise SystemExit(f"Taxonomy names not present in data: {sorted(unknown)}")
    out = pd.DataFrame(rows)
    out.to_csv(HERE / "family_taxonomy.csv", index=False)
    summary = out.groupby("category").agg(families=("family", "size"), samples=("samples", "sum"))
    print(summary.to_string())


if __name__ == "__main__":
    main()
