"""Generate and save every train/test split and CV fold, with seeds.

Run after compute_embeddings.py, so the dataset CSVs hold the final molecule set.

Regression datasets (CD, HOF, IS), written to 01_DATASETS/<ds>/:
  random_seed{s}_split_test.npy            s = 0..N_RANDOM-1, 80/20 random split
  cluster_seed{c}_label{k}_split_test.npy  leave-one-cluster-out: molecules are
                                           clustered into 5 groups (ECFP4 ->
                                           TruncatedSVD(200) -> MiniBatchKMeans,
                                           as in the original notebook) with
                                           clustering seed c; cluster k is the
                                           test set. N_CLUSTER_SEEDS x 5 splits.
IS classification, written to 08_CLASSIFICATION/01_DATASETS/<scheme>/:
  random_seed{s}_split_test.npy            stratified on that scheme's labels

Each split also gets <name>_cv_folds.npy: one entry per dataset row, the
5-fold CV fold (0-4) for training rows and -1 for test rows. CV uses KFold
(stratified for classification) with the split's seed.

splits_manifest.json in each directory records the method, seeds, sizes and a
hash of the ordered mol_id list, so a split can be checked against the dataset.

    python 05_PY_SCRIPTS/make_splits.py [--n-random 25] [--n-cluster-seeds 5]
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
from sklearn.model_selection import KFold, StratifiedKFold, train_test_split
from sklearn.preprocessing import normalize

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from modules.preprocessing import CLASS_CUTOFFS  # noqa: E402
from modules.provenance import collect_provenance  # noqa: E402

TEST_SIZE = 0.2
N_FOLDS = 5
N_CLUSTERS = 5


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


def cluster_labels(smiles: list[str], seed: int) -> np.ndarray:
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    X = np.array([gen.GetFingerprintAsNumPy(Chem.MolFromSmiles(s)) for s in smiles], dtype=float)
    n_comp = max(1, min(200, X.shape[1] - 1, X.shape[0] - 1))
    X = normalize(TruncatedSVD(n_components=n_comp, random_state=seed).fit_transform(X))
    km = MiniBatchKMeans(n_clusters=N_CLUSTERS, random_state=seed, batch_size=1024, n_init=50)
    return km.fit_predict(X)


def _clear_old(out_dir: Path) -> None:
    for p in list(out_dir.glob("*_split_test.npy")) + list(out_dir.glob("*_cv_folds.npy")):
        p.unlink()


def _save(out_dir: Path, name: str, test_idx: np.ndarray, folds: np.ndarray) -> None:
    np.save(out_dir / f"{name}_split_test.npy", np.sort(test_idx).astype(np.int64))
    np.save(out_dir / f"{name}_cv_folds.npy", folds)


def regression_splits(csv: Path, n_random: int, n_cluster_seeds: int) -> dict:
    df = pd.read_csv(csv)
    n, out_dir = len(df), csv.parent
    _clear_old(out_dir)
    splits = []
    for s in range(n_random):
        _, test = train_test_split(np.arange(n), test_size=TEST_SIZE, random_state=s)
        _save(out_dir, f"random_seed{s}", test, cv_folds(n, test, s))
        splits.append({"name": f"random_seed{s}", "type": "random", "seed": s, "n_test": len(test)})
    for c in range(n_cluster_seeds):
        labels = cluster_labels(df["SMILES"].tolist(), seed=c)
        for k in range(N_CLUSTERS):
            test = np.where(labels == k)[0]
            name = f"cluster_seed{c}_label{k}"
            _save(out_dir, name, test, cv_folds(n, test, c))
            splits.append({"name": name, "type": "cluster", "seed": c, "cluster": k,
                           "n_test": len(test)})
    return {"dataset_csv": csv.name, "n_molecules": n,
            "mol_id_hash": dataset_hash(df["mol_id"]), "test_size": TEST_SIZE,
            "n_folds": N_FOLDS, "cluster_method": "ECFP4(2048) -> TruncatedSVD(200) -> "
            "normalize -> MiniBatchKMeans(5, n_init=50); seed used for SVD and k-means",
            "splits": splits}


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
                           "n_test": len(test)})
        manifests[scheme] = {"dataset_csv": csv.name, "n_molecules": n,
                             "mol_id_hash": dataset_hash(df["mol_id"]), "label": scheme,
                             "test_size": TEST_SIZE, "n_folds": N_FOLDS, "splits": splits}
    return manifests


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-random", type=int, default=25)
    ap.add_argument("--n-cluster-seeds", type=int, default=5)
    ap.add_argument("--root", type=Path, default=REPO_ROOT, help="repo-shaped output root")
    args = ap.parse_args()
    prov = collect_provenance()

    for ds in ("CD", "HOF", "IS"):
        csv = args.root / f"01_DATASETS/{ds}/{ds}.csv"
        man = regression_splits(csv, args.n_random, args.n_cluster_seeds)
        man["provenance"] = prov
        (csv.parent / "splits_manifest.json").write_text(json.dumps(man, indent=2, default=str))
        print(f"{ds}: {len(man['splits'])} splits")

    csv = args.root / "08_CLASSIFICATION/01_DATASETS/combined_IS_dataset.csv"
    for scheme, man in classification_splits(csv, args.n_random).items():
        man["provenance"] = prov
        (csv.parent / scheme / "splits_manifest.json").write_text(json.dumps(man, indent=2, default=str))
        print(f"IS classification {scheme}: {len(man['splits'])} splits")


if __name__ == "__main__":
    main()
