"""ESI figure: residuals against observed value with a rolling mean (was Figure S.3).

Same representations, head and splits as fig_parity.py: residual (observed - predicted)
for every test prediction pooled over the 25 random splits, with a rolling mean over
WINDOW neighbouring points (sorted by observed value) to show regression to the mean.

    python 05_PY_SCRIPTS/paper/figS_residuals.py
Writes figures/esi/figS_residuals.pdf/.png and .csv
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import common as C

NAME = Path(__file__).stem
SHOWN = ["hq_descriptor", "maceoff_large"]
COLORS = ["#E69F00", "#0072B2"]  # Okabe-Ito
MODEL = "xgboost"
SPLIT = "random"
WINDOW = 50

df, preds = C.load_regression(predictions=True)
note = C.coverage(df[df.split_type == SPLIT], C.DATASETS, C.REG_HEADS, f"regression, {SPLIT} splits")
P = preds[(preds.split_type == SPLIT) & (preds.model == MODEL) & preds.embedding.isin(SHOWN)].copy()
P["residual"] = P.y_true - P.y_pred

fig, axes = plt.subplots(1, 3, figsize=(10, 3.2))
for ax, ds in zip(axes, C.DATASETS):
    for emb, col in zip(SHOWN, COLORS):
        g = P[(P.dataset == ds) & (P.embedding == emb)].sort_values("y_true")
        ax.scatter(g.y_true, g.residual, s=6, alpha=0.2, color=col, edgecolor="none")
        ax.plot(g.y_true, g.residual.rolling(WINDOW, center=True).mean(), color=col, lw=2,
                label=f"{C.REPS[emb]}-{C.REG_HEADS[MODEL]}")
    ax.axhline(0, color="grey", lw=1, ls="--")
    ax.set_xlabel(f"Observed {C.DATASET_LABELS[ds]}", fontsize=8)
    ax.set_ylabel("Observed - predicted", fontsize=8)
axes[0].legend(fontsize=8, frameon=False)
fig.tight_layout()

C.save_fig(fig, NAME, C.ESI, P, note)
