"""Main-text figure: parity plots for selected representations (was Figure 2).

Observed vs predicted test values for SHOWN representations with the MODEL head, pooled over
the 25 random splits (each molecule appears in several test sets). One column per dataset.

    python 05_PY_SCRIPTS/paper/fig_parity.py
Writes figures/main/fig_parity.pdf/.png and .csv (the plotted points)
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import common as C

NAME = Path(__file__).stem
SHOWN = ["hq_descriptor", "maceoff_large"]  # rows; as in the original Figure 2
MODEL = "xgboost"
SPLIT = "random"

df, preds = C.load_regression(predictions=True)
note = C.coverage(df[df.split_type == SPLIT], C.DATASETS, C.REG_HEADS, f"regression, {SPLIT} splits")
P = preds[(preds.split_type == SPLIT) & (preds.model == MODEL) & preds.embedding.isin(SHOWN)]

fig, axes = plt.subplots(len(SHOWN), 3, figsize=(9, 3 * len(SHOWN)), squeeze=False)
for j, ds in enumerate(C.DATASETS):
    d = P[P.dataset == ds]
    lo, hi = (d[["y_true", "y_pred"]].min().min(), d[["y_true", "y_pred"]].max().max()) if len(d) else (0, 1)
    for i, emb in enumerate(SHOWN):
        ax = axes[i, j]
        g = d[d.embedding == emb]
        ax.plot([lo, hi], [lo, hi], color="grey", lw=1, ls="--")
        ax.scatter(g.y_true, g.y_pred, s=8, alpha=0.3, color="#0072B2", edgecolor="none")
        if len(g):
            rmse = np.sqrt(np.mean((g.y_true - g.y_pred) ** 2))
            ax.text(0.04, 0.96, f"RMSE = {rmse:.{C.DIGITS[ds]}f}\n{g.split.nunique()} splits",
                    transform=ax.transAxes, va="top", fontsize=8)
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_aspect("equal")
        ax.set_title(f"{C.REPS[emb]}-{C.REG_HEADS[MODEL]}", fontsize=9)
        ax.set_xlabel(f"Observed {C.DATASET_LABELS[ds]}", fontsize=8)
        ax.set_ylabel(f"Predicted {C.DATASET_LABELS[ds]}", fontsize=8)
fig.tight_layout()

C.save_fig(fig, NAME, C.MAIN, P, note)
