"""ESI figure: 2D PCA projection of each dataset, coloured by cluster and by target (R4.1).

Uses the same features as the cluster splits (ECFP4 -> TruncatedSVD(200) -> unit length,
via make_splits.cluster_features) and the saved cluster labels (01_DATASETS/<ds>/
cluster_labels.npy). Top row: coloured by cluster; bottom row: coloured by target value.
The axis labels give the variance explained by each component.

    python 05_PY_SCRIPTS/paper/figS_cluster_projection.py
Writes figures/esi/figS_cluster_projection.pdf/.png and .csv (coordinates per molecule)
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

import common as C

sys.path.insert(0, str(C.ROOT / "05_PY_SCRIPTS"))
from make_splits import cluster_features  # noqa: E402

NAME = Path(__file__).stem

fig, axes = plt.subplots(2, 3, figsize=(11, 6.5))
out = []
for j, ds in enumerate(C.DATASETS):
    data = pd.read_csv(C.ROOT / f"01_DATASETS/{ds}/{ds}.csv")
    labels = np.load(C.ROOT / f"01_DATASETS/{ds}/cluster_labels.npy")
    pca = PCA(n_components=2, random_state=0)
    xy = pca.fit_transform(cluster_features(data["SMILES"].tolist()))
    ev = pca.explained_variance_ratio_ * 100
    top = axes[0, j].scatter(xy[:, 0], xy[:, 1], c=labels, cmap="tab10", vmin=-0.5, vmax=9.5,
                             s=8, edgecolor="none")
    bottom = axes[1, j].scatter(xy[:, 0], xy[:, 1], c=data["val"], cmap="viridis", s=8, edgecolor="none")
    axes[0, j].set_title(C.DATASET_LABELS[ds].split(" (")[0])
    fig.colorbar(top, ax=axes[0, j], ticks=range(10), label="Cluster")
    fig.colorbar(bottom, ax=axes[1, j], label=C.DATASET_LABELS[ds])
    for ax in axes[:, j]:
        ax.set_xlabel(f"PC1 ({ev[0]:.1f}%)", fontsize=8)
        ax.set_ylabel(f"PC2 ({ev[1]:.1f}%)", fontsize=8)
    out.append(pd.DataFrame({"dataset": ds, "mol_id": data["mol_id"], "PC1": xy[:, 0], "PC2": xy[:, 1],
                             "cluster": labels, "target": data["val"]}))
fig.tight_layout()

C.save_fig(fig, NAME, C.ESI, pd.concat(out, ignore_index=True))
