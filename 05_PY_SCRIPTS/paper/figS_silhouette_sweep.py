"""ESI figure: silhouette score against number of clusters k (fig:silhouette_sweep).

Needs 07_OUTPUTS/cluster_quality/cluster_quality_summary.csv, made by
    python 05_PY_SCRIPTS/cluster_quality.py --k-min 2 --k-max 20 --seeds 5

    python 05_PY_SCRIPTS/paper/figS_silhouette_sweep.py
Writes figures/esi/figS_silhouette_sweep.pdf/.png and .csv
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

import common as C

NAME = Path(__file__).stem
TITLE = {"CD": r"$\rho_{cryst}$", "HOF": "HOF", "IS": "IS"}

summ = pd.read_csv(C.RESULTS / "cluster_quality/cluster_quality_summary.csv")
fig, axes = plt.subplots(1, 3, figsize=(9, 2.8), sharey=True)
for ax, ds in zip(axes, C.DATASETS):
    g = summ[summ["dataset"] == ds].sort_values("k")
    ax.fill_between(g["k"], g["silhouette"] - g["silhouette_sd"], g["silhouette"] + g["silhouette_sd"],
                    color="#0072B2", alpha=0.2, lw=0)
    ax.plot(g["k"], g["silhouette"], color="#0072B2", marker="o", ms=3, lw=1.5)
    ax.axvline(10, color="grey", ls="--", lw=0.8)
    ax.set_title(TITLE[ds])
    ax.set_xlabel(r"Number of clusters $k$")
    ax.set_xticks(range(2, 21, 2))
    ax.grid(alpha=0.3)
axes[0].set_ylabel("Silhouette score")
fig.tight_layout()

C.save_fig(fig, NAME, C.ESI, summ)
