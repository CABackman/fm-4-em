"""Main-text figure: mean rank of each prediction head for each representation (was Figure 4).

Within every dataset x representation x split, the four prediction heads are ranked by
test RMSE (1 = lowest). Only settings where all four heads finished are ranked, so every
row of the heat map sums to 1 + 2 + 3 + 4 = 10. Ranks are averaged over the three datasets
and 25 splits; random and cluster splits are shown in separate panels.

    python 05_PY_SCRIPTS/paper/fig_head_ranks.py
Writes figures/main/fig_head_ranks.pdf/.png and .csv
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import common as C

NAME = Path(__file__).stem
BLOCK = ["dataset", "embedding", "split"]

df = C.load_regression()
notes = [C.coverage(df[df.split_type == s], C.DATASETS, C.REG_HEADS, f"regression, {s} splits")
         for s in ("random", "cluster")]
ranked = C.per_split_ranks(df, BLOCK, "model", len(C.REG_HEADS), "RMSE", lower_is_better=True)
mean = (ranked.groupby(["split_type", "embedding", "model"])
              .agg(mean_rank=("rank", "mean"), n_settings=("rank", "size")).reset_index())

fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), sharey=True)
for ax, split in zip(axes, ("random", "cluster")):
    m = (mean[mean.split_type == split].pivot(index="embedding", columns="model", values="mean_rank")
         .reindex(index=list(C.REPS), columns=list(C.REG_HEADS)))
    ax.imshow(m.values, cmap="Blues_r", vmin=1, vmax=4, aspect="auto")
    for i in range(m.shape[0]):
        for j in range(m.shape[1]):
            v = m.values[i, j]
            if not np.isnan(v):
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8,
                        color="white" if v < 2.5 else "black")
    ax.set_xticks(range(len(C.REG_HEADS)), C.REG_HEADS.values())
    ax.set_yticks(range(len(C.REPS)), C.REPS.values())
    ax.set_title(f"{split.capitalize()} splits")
    ax.set_xlabel("Prediction head")
fig.colorbar(axes[1].images[0], ax=axes, label="Mean rank (1 = lowest RMSE)", shrink=0.8)

C.save_fig(fig, NAME, C.MAIN, mean, "".join(notes))
