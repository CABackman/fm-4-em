"""ESI figure: IS values by source for the molecules in the final IS set (Figure S.2).

Each source's uncensored measurements (median per molecule within a source) before merging
across sources, so a molecule can appear under more than one source.

    python 05_PY_SCRIPTS/paper/figS_IS_by_source.py
Writes figures/esi/figS_IS_by_source.pdf/.png and .csv
"""
import importlib.util
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import common as C

NAME = Path(__file__).stem
D = C.ROOT / "01_DATASETS"

# load modules/preprocessing.py directly so modules/__init__ (torch) is not needed
spec = importlib.util.spec_from_file_location("pp", C.ROOT / "modules/preprocessing.py")
pp = importlib.util.module_from_spec(spec)
sys.modules["pp"] = pp
spec.loader.exec_module(pp)

IS = pd.read_csv(D / "IS/IS.csv")
log = pp.CleaningLog()
cfg = pp.CleaningConfig(manual_exclusions_csv=D / "manual_exclusions.csv")
m = pp.load_is_measurements(D)
m = m[m.value_J.notna()]
m = pp._standardise(m, "IS", log)
m = pp._apply_manual_exclusions(m, "IS", log, cfg)
m = m[m.censor == "="]
m["ln"] = np.log(m.value_J)
per = m.groupby(["source", "mol_id"]).ln.median().reset_index()
per = per[per.mol_id.isin(set(IS.mol_id))]

plt.rcParams.update({"font.size": 9})
fig, ax = plt.subplots(figsize=(5, 3.4))
bins = np.linspace(per.ln.min(), per.ln.max(), 26)
cols = {"MATHIEU": "#E1812C", "MARRS": "#3A923A", "QUAYLE": "#3274A1"}
for src, lab in [("QUAYLE", "Quayle"), ("MARRS", "Marrs"), ("MATHIEU", "Mathieu")]:
    x = per[per.source == src].ln
    ax.hist(x, bins=bins, histtype="step", lw=1.6, color=cols[src], label=f"{lab} ($n$ = {len(x)})")
ax.set_xlabel("ln(IS / J)")
ax.set_ylabel("Molecules")
ax.legend(frameon=False)
fig.tight_layout()

C.save_fig(fig, NAME, C.ESI, per)
