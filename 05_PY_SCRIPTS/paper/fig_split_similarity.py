"""Main-text figure: train-test nearest-neighbour Tanimoto similarity, random vs cluster
splits (fig:cluster_split_similarity, was Figure 3).

For every test molecule, T is its maximum Tanimoto similarity (ECFP4, 2048 bits)
to any training molecule. Plots the fraction of test molecules with similarity
>= T: thin lines are individual splits, bold lines pool all 25 splits of a type.

    python 05_PY_SCRIPTS/paper/fig_split_similarity.py
Writes figures/main/fig_split_similarity.pdf/.png and .csv (median T and fractions per
dataset and split type, the numbers quoted in the text).
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator

import common as C

NAME = Path(__file__).stem
DATA = C.ROOT / "01_DATASETS"
COLORS = {"random": "#0072B2", "cluster": "#D55E00"}
TITLES = {"CD": r"$\rho_{cryst}$", "HOF": "HOF", "IS": "IS"}


def load_test(ds_dir, split, n):
    try:
        return np.load(ds_dir / f"{split['name']}_split_test.npy")
    except ValueError:  # file is an LFS pointer; rebuild cluster split from labels
        labels = np.load(ds_dir / "cluster_labels.npy")
        test = np.where(np.isin(labels, split["held_out_clusters"]))[0]
        assert len(test) == split["n_test"]
        return test


def nn_similarity(ds):
    ds_dir = DATA / ds
    df = pd.read_csv(ds_dir / f"{ds}.csv")
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    fps = [gen.GetFingerprint(Chem.MolFromSmiles(s)) for s in df["SMILES"]]
    sim = np.array([DataStructs.BulkTanimotoSimilarity(f, fps) for f in fps])
    manifest = json.loads((ds_dir / "splits_manifest.json").read_text())
    out = {"random": [], "cluster": []}
    for split in manifest["splits"]:
        test = load_test(ds_dir, split, len(df))
        train = np.setdiff1d(np.arange(len(df)), test)
        out["random" if split["type"] == "random" else "cluster"].append(sim[np.ix_(test, train)].max(1))
    return out


def survival(x, grid):
    x = np.sort(x)
    return 1 - np.searchsorted(x, grid, side="left") / len(x)


grid = np.linspace(0, 1, 501)
fig, axes = plt.subplots(1, 3, figsize=(9, 3.0), sharey=True)
rows = []
for ax, ds in zip(axes, ["CD", "HOF", "IS"]):
    res = nn_similarity(ds)
    for kind, splits in res.items():
        for s in splits:
            ax.plot(grid, survival(s, grid), color=COLORS[kind], lw=0.5, alpha=0.25)
        pooled = np.concatenate(splits)
        ax.plot(grid, survival(pooled, grid), color=COLORS[kind], lw=2)
        rows.append({"dataset": ds, "split": kind, "median_T": np.median(pooled),
                     "frac_T_ge_0.7": (pooled >= 0.7).mean(), "frac_T_lt_0.4": (pooled < 0.4).mean()})
    ax.axvline(0.7, color="grey", ls="--", lw=0.8)
    ax.set_title(TITLES[ds])
    ax.set_xlabel(r"$T$")
    ax.set_xlim(0.1, 1.0)
    ax.grid(alpha=0.3)
axes[0].set_ylabel(r"Fraction of test molecules $\geq T$")
handles = [plt.Line2D([], [], color=COLORS["random"], lw=2, label="Random"),
           plt.Line2D([], [], color=COLORS["cluster"], lw=2, label="Cluster"),
           plt.Line2D([], [], color="grey", lw=0.5, label="Individual split")]
fig.legend(handles=handles, loc="upper center", ncol=3, frameon=False)
fig.tight_layout(rect=(0, 0, 1, 0.92))
print(pd.DataFrame(rows).round(2).to_string(index=False))
C.save_fig(fig, NAME, C.MAIN, pd.DataFrame(rows))
