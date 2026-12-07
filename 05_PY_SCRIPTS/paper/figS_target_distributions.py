"""ESI figure: distributions of the three regression targets (Figure S.1).

    python 05_PY_SCRIPTS/paper/figS_target_distributions.py
Writes figures/esi/figS_target_distributions.pdf/.png and .csv
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

import common as C

NAME = Path(__file__).stem
AXIS = {"CD": r"$\rho_{cryst}$ / g cm$^{-3}$", "HOF": r"HOF / kJ mol$^{-1}$", "IS": "ln(IS / J)"}
TITLE = {"CD": r"$\rho_{cryst}$", "HOF": "HOF", "IS": "IS"}

plt.rcParams.update({"font.size": 9})
fig, axes = plt.subplots(1, 3, figsize=(9, 3.0))
out = []
for ax, ds in zip(axes, C.DATASETS):
    d = pd.read_csv(C.ROOT / f"01_DATASETS/{ds}/{ds}.csv")
    v = ax.violinplot(d["val"], showmedians=True, showextrema=True)
    for b in v["bodies"]:
        b.set_facecolor("#3274A1")
        b.set_alpha(0.8)
        b.set_edgecolor("k")
    for k in ("cmedians", "cmins", "cmaxes", "cbars"):
        v[k].set_color("k")
        v[k].set_linewidth(0.8)
    ax.set_title(f"{TITLE[ds]} ($N$ = {len(d)})")
    ax.set_ylabel(AXIS[ds])
    ax.set_xticks([])
    ax.grid(axis="y", alpha=0.3)
    out.append(pd.DataFrame({"dataset": ds, "mol_id": d["mol_id"], "value": d["val"]}))
fig.tight_layout()

C.save_fig(fig, NAME, C.ESI, pd.concat(out, ignore_index=True))
