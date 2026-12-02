"""Cluster-quality metrics over k, to justify the number of clusters (R4).

Uses the same featurisation as make_splits.py (ECFP4 -> TruncatedSVD(200) ->
L2 normalise -> MiniBatchKMeans) and reports, for each dataset, k and seed:
silhouette (higher is better), Davies-Bouldin (lower is better),
Calinski-Harabasz (higher is better), and the smallest/largest cluster size.

    python 05_PY_SCRIPTS/cluster_quality.py --k-min 2 --k-max 20 --seeds 5

Writes 07_OUTPUTS/cluster_quality/cluster_quality.csv and a summary
(mean over seeds) to cluster_quality_summary.csv.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator
from sklearn.cluster import MiniBatchKMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics import calinski_harabasz_score, davies_bouldin_score, silhouette_score
from sklearn.preprocessing import normalize

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from modules.provenance import write_provenance  # noqa: E402


def features(smiles: list[str], seed: int) -> np.ndarray:
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    X = np.array([gen.GetFingerprintAsNumPy(Chem.MolFromSmiles(s)) for s in smiles], dtype=float)
    n_comp = max(1, min(200, X.shape[1] - 1, X.shape[0] - 1))
    return normalize(TruncatedSVD(n_components=n_comp, random_state=seed).fit_transform(X))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--k-min", type=int, default=2)
    ap.add_argument("--k-max", type=int, default=20)
    ap.add_argument("--seeds", type=int, default=5)
    args = ap.parse_args()

    rows = []
    for ds in ("CD", "HOF", "IS"):
        smiles = pd.read_csv(REPO_ROOT / f"01_DATASETS/{ds}/{ds}.csv")["SMILES"].tolist()
        for seed in range(args.seeds):
            X = features(smiles, seed)
            for k in range(args.k_min, args.k_max + 1):
                labels = MiniBatchKMeans(n_clusters=k, random_state=seed, batch_size=1024,
                                         n_init=50).fit_predict(X)
                sizes = np.bincount(labels, minlength=k)
                rows.append({"dataset": ds, "n": len(smiles), "seed": seed, "k": k,
                             "silhouette": silhouette_score(X, labels),
                             "davies_bouldin": davies_bouldin_score(X, labels),
                             "calinski_harabasz": calinski_harabasz_score(X, labels),
                             "min_cluster": int(sizes.min()), "max_cluster": int(sizes.max())})
        print(f"{ds}: done")

    out = REPO_ROOT / "07_OUTPUTS/cluster_quality"
    out.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(out / "cluster_quality.csv", index=False)
    summ = df.groupby(["dataset", "k"]).agg(
        silhouette=("silhouette", "mean"), silhouette_sd=("silhouette", "std"),
        davies_bouldin=("davies_bouldin", "mean"), calinski_harabasz=("calinski_harabasz", "mean"),
        min_cluster=("min_cluster", "min"), max_cluster=("max_cluster", "max")).reset_index()
    summ.to_csv(out / "cluster_quality_summary.csv", index=False)
    write_provenance(out, extra=vars(args))
    print(summ.round(3).to_string(index=False))
    plot(out / "cluster_quality_summary.csv", out / "k_vs_silhouette.png")



def plot(summary_csv: Path, out_png: Path) -> None:
    """k vs silhouette (mean ± SD over seeds), one panel per dataset."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    s = pd.read_csv(summary_csv)
    dsets = list(s["dataset"].unique())
    fig, axes = plt.subplots(1, len(dsets), figsize=(4 * len(dsets), 3.2), sharey=True, dpi=200)
    for ax, ds in zip(np.atleast_1d(axes), dsets):
        g = s[s["dataset"] == ds]
        ax.fill_between(g["k"], g["silhouette"] - g["silhouette_sd"],
                        g["silhouette"] + g["silhouette_sd"], color="#257de0", alpha=0.18, lw=0)
        ax.plot(g["k"], g["silhouette"], color="#257de0", lw=2, marker="o", ms=4)
        b = g.loc[g["silhouette"].idxmax()]
        ax.annotate(f"max at k={int(b.k)}", (b.k, b.silhouette), xytext=(0, 10),
                    textcoords="offset points", fontsize=8, color="#191919",
                    ha="left" if b.k < 5 else ("right" if b.k > 16 else "center"))
        ax.set_xticks(range(2, int(g["k"].max()) + 1, 2))
        ax.set_title(f"{ds} (n={int(pd.read_csv(REPO_ROOT / f'01_DATASETS/{ds}/{ds}.csv').shape[0])})",
                     fontsize=10, color="#191919")
        ax.set_xlabel("k (number of clusters)", color="#666666")
        ax.grid(axis="y", lw=0.5, color="#dddddd")
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    np.atleast_1d(axes)[0].set_ylabel("silhouette (mean ± SD, 5 seeds)", color="#666666")
    fig.tight_layout()
    fig.savefig(out_png)


if __name__ == "__main__":
    if "--plot-only" in sys.argv:
        o = REPO_ROOT / "07_OUTPUTS/cluster_quality"
        plot(o / "cluster_quality_summary.csv", o / "k_vs_silhouette.png")
    else:
        main()
