"""Main-text figure: confusion matrices for each class scheme (was Figure 5).

Confusion matrices of SHOWN representations with the MODEL head, as the mean count over the
25 stratified random splits. Rows: true class, columns: predicted class (class 0 = most
sensitive).

    python 05_PY_SCRIPTS/paper/fig_confusion_matrices.py
Writes figures/main/fig_confusion_matrices.pdf/.png and .csv
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import common as C

NAME = Path(__file__).stem
SHOWN = ["hq_descriptor", "chemeleon"]  # rows; as in the original Figure 5
MODEL = "xgboost"

df = C.load_classification()
note = C.coverage(df, C.SCHEMES, C.CLS_HEADS, "classification")

fig, axes = plt.subplots(len(SHOWN), 4, figsize=(12, 3 * len(SHOWN)), squeeze=False)
rows = []
for i, emb in enumerate(SHOWN):
    for j, (scheme, sname) in enumerate(C.SCHEMES.items()):
        ax = axes[i, j]
        g = df[(df.embedding == emb) & (df.model == MODEL) & (df.dataset == scheme)] if len(df) else df
        ax.set_title(f"{C.REPS[emb]}-{C.CLS_HEADS[MODEL]}, {sname.lower()} ({len(g)} splits)", fontsize=9)
        if not len(g):
            ax.axis("off")
            continue
        cm = np.mean([np.array(m) for m in g.confusion_matrix], axis=0)
        ax.imshow(cm, cmap="Blues")
        for (t, p), v in np.ndenumerate(cm):
            ax.text(p, t, f"{v:.1f}", ha="center", va="center", fontsize=8,
                    color="white" if v > cm.max() / 2 else "black")
            rows.append({"embedding": emb, "scheme": scheme, "true": t, "pred": p, "mean_count": v})
        ax.set_xticks(range(len(cm)))
        ax.set_yticks(range(len(cm)))
        ax.set_xlabel("Predicted class", fontsize=8)
        ax.set_ylabel("True class", fontsize=8)
fig.tight_layout()

C.save_fig(fig, NAME, C.MAIN, pd.DataFrame(rows), note)
