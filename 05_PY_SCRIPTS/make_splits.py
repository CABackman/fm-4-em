"""Generate and save every train/test split and CV fold, with seeds.

Run after compute_embeddings.py, so the dataset CSVs hold the final molecule set.

Regression datasets (CD, HOF, IS), written to 01_DATASETS/<ds>/:
  random_seed{s}_split_test.npy            s = 0..N_RANDOM-1, 80/20 random split
  cluster_seed{s}_split_test.npy           s = 0..N_CLUSTER-1. Molecules are
                                           clustered once (ECFP4 -> TruncatedSVD(200)
                                           -> normalise -> MiniBatchKMeans) into a
                                           fixed k = 10 for every dataset. The
                                           silhouette sweep (k = 2..20, saved in the
                                           manifest; see cluster_quality.py) is flat
                                           at 0.08-0.12 with no stable peak, so k is
                                           not data-driven; 10 gives enough cluster
                                           combinations for 25 distinct ~20% hold-outs. Each split shuffles the
                                           clusters with seed s and holds out whole
                                           clusters until the test set is as close
                                           as possible to 20% of molecules.
IS classification, written to 08_CLASSIFICATION/01_DATASETS/<scheme>/:
  random_seed{s}_split_test.npy            stratified on that scheme's labels

Each split also gets <name>_cv_folds.npy: one entry per dataset row, the
5-fold CV fold (0-4) for training rows and -1 for test rows. CV uses KFold
(stratified for classification) with the split's seed.

splits_manifest.json in each directory records the method, seeds, sizes and a
hash of the ordered mol_id list, so a split can be checked against the dataset.

    python 05_PY_SCRIPTS/make_splits.py [--n-random 25] [--n-cluster 25]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator
from sklearn.cluster import MiniBatchKMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics import silhouette_score
from sklearn.model_selection import KFold, StratifiedKFold, train_test_split
from sklearn.preprocessing import normalize

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from modules.preprocessing import CLASS_CUTOFFS  # noqa: E402
from modules.provenance import collect_provenance  # noqa: E402

TEST_SIZE = 0.2
N_FOLDS = 5
CLUSTER_SEED = 0  # seed for the single clustering of each dataset
N_CLUSTERS = 10


def dataset_hash(mol_ids: pd.Series) -> str:
    return hashlib.sha256("\n".join(mol_ids.astype(str)).encode()).hexdigest()[:16]


def cv_folds(n: int, test_idx: np.ndarray, seed: int, y: np.ndarray | None = None) -> np.ndarray:
    folds = np.full(n, -1, dtype=np.int64)
    train_idx = np.setdiff1d(np.arange(n), test_idx)
    kf = (StratifiedKFold(N_FOLDS, shuffle=True, random_state=seed) if y is not None
          else KFold(N_FOLDS, shuffle=True, random_state=seed))
    split_iter = kf.split(train_idx, y[train_idx]) if y is not None else kf.split(train_idx)
    for f, (_, val) in enumerate(split_iter):
        folds[train_idx[val]] = f
    return folds


def cluster_features(smiles: list[str], seed: int = CLUSTER_SEED) -> np.ndarray:
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    X = np.array([gen.GetFingerprintAsNumPy(Chem.MolFromSmiles(s)) for s in smiles], dtype=float)
    n_comp = max(1, min(200, X.shape[1] - 1, X.shape[0] - 1))
    return normalize(TruncatedSVD(n_components=n_comp, random_state=seed).fit_transform(X))


def choose_k(X: np.ndarray, k_min: int, k_max: int) -> tuple[int, list[dict]]:
    """k with the highest silhouette; returns k and the full sweep."""
    sweep = []
    for k in range(k_min, k_max + 1):
        labels = MiniBatchKMeans(n_clusters=k, random_state=CLUSTER_SEED, batch_size=1024,
                                 n_init=50).fit_predict(X)
        sweep.append({"k": k, "silhouette": float(silhouette_score(X, labels))})
    best = max(sweep, key=lambda r: r["silhouette"])["k"]
    return best, sweep


def multi_cluster_test(labels: np.ndarray, seed: int) -> tuple[np.ndarray, list[int]]:
    """Shuffle clusters; hold out the prefix whose size is closest to TEST_SIZE."""
    n = len(labels)
    order = np.random.default_rng(seed).permutation(np.unique(labels))
    sizes = np.array([(labels == c).sum() for c in order])
    cum = np.cumsum(sizes)
    m = int(np.argmin(np.abs(cum - TEST_SIZE * n))) + 1
    held = [int(c) for c in order[:m]]
    return np.where(np.isin(labels, held))[0], held


def _clear_old(out_dir: Path) -> None:
    for p in (list(out_dir.glob("*_split_test.npy")) + list(out_dir.glob("*_cv_folds.npy"))
              + list(out_dir.glob("cluster_labels.npy"))):
        p.unlink()


def _save(out_dir: Path, name: str, test_idx: np.ndarray, folds: np.ndarray) -> None:
    np.save(out_dir / f"{name}_split_test.npy", np.sort(test_idx).astype(np.int64))
    np.save(out_dir / f"{name}_cv_folds.npy", folds)


def regression_splits(csv: Path, n_random: int, n_cluster: int, k_min: int, k_max: int) -> dict:
    df = pd.read_csv(csv)
    n, out_dir = len(df), csv.parent
    _clear_old(out_dir)
    splits = []
    for s in range(n_random):
        _, test = train_test_split(np.arange(n), test_size=TEST_SIZE, random_state=s)
        _save(out_dir, f"random_seed{s}", test, cv_folds(n, test, s))
        splits.append({"name": f"random_seed{s}", "type": "random", "seed": s,
                       "n_test": len(test), "n_train": n - len(test)})
    X = cluster_features(df["SMILES"].tolist())
    best_k, sweep = choose_k(X, k_min, k_max)
    k = N_CLUSTERS
    labels = MiniBatchKMeans(n_clusters=k, random_state=CLUSTER_SEED, batch_size=1024,
                             n_init=50).fit_predict(X)
    np.save(out_dir / "cluster_labels.npy", labels.astype(np.int64))
    # Draw cluster subsets with seeds 0, 1, 2, ... and keep the first n_cluster
    # that are distinct and hold out between 10% and 30% of molecules. The seed
    # that produced each split is recorded in its name and the manifest.
    seen, accepted, s = set(), [], 0
    while len(accepted) < n_cluster:
        test, held = multi_cluster_test(labels, s)
        key = tuple(sorted(held))
        if key not in seen and 0.10 <= len(test) / n <= 0.30:
            seen.add(key)
            accepted.append((s, test, held))
        s += 1
        if s > 10_000:
            raise RuntimeError("could not find enough distinct cluster splits")
    for s, test, held in accepted:
        name = f"cluster_seed{s}"
        _save(out_dir, name, test, cv_folds(n, test, s))
        splits.append({"name": name, "type": "cluster", "seed": s, "held_out_clusters": held,
                       "n_test": len(test), "n_train": n - len(test)})
    clustering = {"method": "ECFP4(2048) -> TruncatedSVD(200) -> L2 normalise -> "
                  "MiniBatchKMeans(n_init=50)", "seed": CLUSTER_SEED, "k": k,
                  "k_selection": "fixed (silhouette flat over k=2-20, no stable peak)",
                  "silhouette_argmax_seed0": best_k, "silhouette_sweep": sweep,
                  "cluster_sizes": np.bincount(labels).tolist()}
    return {"dataset_csv": csv.name, "n_molecules": n,
            "mol_id_hash": dataset_hash(df["mol_id"]), "test_size": TEST_SIZE,
            "n_folds": N_FOLDS, "clustering": clustering, "splits": splits}


def classification_splits(csv: Path, n_random: int) -> dict[str, dict]:
    df = pd.read_csv(csv)
    n = len(df)
    manifests = {}
    for scheme in CLASS_CUTOFFS:
        out_dir = csv.parent / scheme
        out_dir.mkdir(exist_ok=True)
        _clear_old(out_dir)
        y = df[scheme].to_numpy()
        splits = []
        for s in range(n_random):
            _, test = train_test_split(np.arange(n), test_size=TEST_SIZE, random_state=s, stratify=y)
            _save(out_dir, f"random_seed{s}", test, cv_folds(n, test, s, y))
            splits.append({"name": f"random_seed{s}", "type": "random_stratified", "seed": s,
                           "n_test": len(test), "n_train": n - len(test),
                           "test_class_counts": np.bincount(y[test]).tolist()})
        manifests[scheme] = {"dataset_csv": csv.name, "n_molecules": n,
                             "mol_id_hash": dataset_hash(df["mol_id"]), "label": scheme,
                             "test_size": TEST_SIZE, "n_folds": N_FOLDS, "splits": splits}
    return manifests


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-random", type=int, default=25)
    ap.add_argument("--n-cluster", type=int, default=25)
    ap.add_argument("--k-min", type=int, default=2)
    ap.add_argument("--k-max", type=int, default=20)
    ap.add_argument("--root", type=Path, default=REPO_ROOT, help="repo-shaped output root")
    args = ap.parse_args()
    prov = collect_provenance()

    for ds in ("CD", "HOF", "IS"):
        csv = args.root / f"01_DATASETS/{ds}/{ds}.csv"
        man = regression_splits(csv, args.n_random, args.n_cluster, args.k_min, args.k_max)
        man["provenance"] = prov
        (csv.parent / "splits_manifest.json").write_text(json.dumps(man, indent=2, default=str))
        cl = man["clustering"]
        print(f"{ds}: {len(man['splits'])} splits, k={cl['k']} (sizes {cl['cluster_sizes']})")

    csv = args.root / "08_CLASSIFICATION/01_DATASETS/combined_IS_dataset.csv"
    for scheme, man in classification_splits(csv, args.n_random).items():
        man["provenance"] = prov
        (csv.parent / scheme / "splits_manifest.json").write_text(json.dumps(man, indent=2, default=str))
        print(f"IS classification {scheme}: {len(man['splits'])} splits")


if __name__ == "__main__":
    main()
