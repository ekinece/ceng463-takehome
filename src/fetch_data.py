"""Download both UCI datasets into data/raw (idempotent).

MI complications : UCI #579, DOI 10.24432/C53P5M  (CC BY 4.0)
IR thermography  : UCI #925 (Wang et al., Sensors 2022, 22(1):215)
"""
from pathlib import Path

from ucimlrepo import fetch_ucirepo

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"


def main():
    for uid, sub, name in [(579, "mi", "mi"), (925, "irt", "irt")]:
        out = RAW / sub / f"{name}_original.csv"
        if out.exists():
            print("exists:", out)
            continue
        out.parent.mkdir(parents=True, exist_ok=True)
        d = fetch_ucirepo(id=uid)
        d.data.original.to_csv(out, index=False)
        d.variables.to_csv(RAW / sub / f"{name}_variables.csv", index=False)
        print("saved:", out, d.data.original.shape)


if __name__ == "__main__":
    main()
