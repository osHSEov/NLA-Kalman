from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results"
FIG = ROOT / "figures"


def save(name, rows):
    OUT.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT / (name + ".csv"), index=False)
