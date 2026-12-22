"""Select only clinical columns used in the paper. Run once on the private source."""

import sys
from pathlib import Path

import pandas as pd

from config import OUT, ROOT

source = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "RAW"
OUT.mkdir(exist_ok=True, parents=True)
rows = []
for g, f, cols in [
    ("nCBP", "ncbp", ["rmdq", "sbst", "phq"]),
    ("CBPCE", "cbp", ["painDur", "CurrPain", "PDQ", "BDI", "MQS"]),
    ("CBPOE", "cbp", ["painDur", "CurrPain", "PDQ", "BDI", "MQS"]),
]:
    x = pd.read_csv(source / ("raw_data_" + f) / ("demo_" + f + ".csv"))[["subject"] + cols].copy()
    x.insert(0, "Group", g)
    rows.append(x)
pd.concat(rows, ignore_index=True).to_csv(OUT / "clinical.csv", index=False)
