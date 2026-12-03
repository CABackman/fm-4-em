"""Add the two control/baseline representations for the existing molecule sets.

- rdkit_descriptors       all RDKit 2D descriptors (Descriptors.CalcMolDescriptors).
                          Columns that are non-finite or constant for any molecule
                          of a dataset are removed (recorded in provenance.json).
                          Heavy-tailed columns are log-transformed: any non-negative
                          column whose max exceeds LOG_RANGE_RATIO x (median + 1)
                          becomes log1p(x). The rule uses only the descriptor values
                          (no targets, no splits); in practice it selects Ipc, whose
                          raw values reach ~1e15 and otherwise dominate linear heads
                          on held-out clusters. It was added after the first grid run
                          showed that failure; see the ESI for the raw-descriptor results.
- maceoff_large_randinit  MACE-OFF23 large with its learned weights destroyed: every
                          weight tensor is resampled from a normal distribution with
                          that tensor's own mean and SD (seed 0), which keeps the
                          architecture and activation scale but removes training.
                          Same conformers as maceoff_large (ETKDGv3, seed 42, MMFF,
                          1 conformer), mean-pooled atom descriptors.

These never remove molecules: the molecule sets are fixed by compute_embeddings.py.
If a representation fails for any molecule, the script stops with an error.

    python 05_PY_SCRIPTS/compute_baseline_representations.py [--only rdkit|mace]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from modules.provenance import write_provenance  # noqa: E402

DATASETS = {
    "CD": ("01_DATASETS/CD/CD.csv", "02_EMBEDDINGS/CD"),
    "HOF": ("01_DATASETS/HOF/HOF.csv", "02_EMBEDDINGS/HOF"),
    "IS": ("01_DATASETS/IS/IS.csv", "02_EMBEDDINGS/IS"),
    "IS_classification": ("08_CLASSIFICATION/01_DATASETS/combined_IS_dataset.csv",
                          "08_CLASSIFICATION/02_EMBEDDINGS"),
}


LOG_RANGE_RATIO = 1e4


def rdkit_descriptors(smiles: list[str]) -> tuple[np.ndarray, list[str], list[str], list[str]]:
    from rdkit import Chem
    from rdkit.Chem import Descriptors

    rows = [Descriptors.CalcMolDescriptors(Chem.MolFromSmiles(s)) for s in smiles]
    df = pd.DataFrame(rows).astype(float)
    finite = np.isfinite(df.to_numpy()).all(axis=0)
    varying = df.nunique().to_numpy() > 1
    keep = finite & varying
    removed = [c for c, k in zip(df.columns, keep) if not k]
    df = df.loc[:, keep]
    heavy = (df.min() >= 0) & (df.max() > LOG_RANGE_RATIO * (df.median() + 1))
    logged = list(df.columns[heavy])
    df[logged] = np.log1p(df[logged])
    return df.to_numpy(), list(df.columns), removed, logged


def randomise_weights(model, seed: int = 0) -> None:
    import torch

    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if p.numel() < 2:
                continue
            mean, std = p.mean().item(), p.std().item()
            p.copy_(torch.randn(p.shape, generator=g, dtype=torch.float64).to(p.dtype) * std + mean)


def mace_randinit(smiles: list[str], seed: int = 0) -> np.ndarray:
    import torch
    from mace.calculators.foundations_models import mace_off

    from modules.maceoff_embds import generate_optimized_3d_conformers, rdkit_mol_to_ase_atoms

    calc = mace_off(model="large", device="cuda" if torch.cuda.is_available() else "cpu")
    for m in calc.models:
        randomise_weights(m, seed)
    mols = generate_optimized_3d_conformers(smiles, num_confs=1)
    out = []
    for i, mol in enumerate(mols):
        if mol is None or mol.GetNumConformers() == 0:
            raise RuntimeError(f"no conformer for row {i}: {smiles[i]}")
        out.append(np.asarray(calc.get_descriptors(rdkit_mol_to_ase_atoms(mol, 0))).mean(axis=0))
    arr = np.vstack(out)
    if not np.isfinite(arr).all():
        raise RuntimeError("random-init MACE produced non-finite descriptors")
    return arr


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=["rdkit", "mace"], default=None)
    ap.add_argument("--datasets", nargs="+", default=list(DATASETS))
    a = ap.parse_args()
    for ds in a.datasets:
        csv, emb_dir = DATASETS[ds]
        smiles = pd.read_csv(REPO_ROOT / csv)["SMILES"].tolist()
        emb_dir = REPO_ROOT / emb_dir
        info = {"dataset_csv": csv, "n_molecules": len(smiles)}
        old = emb_dir / "baselines" / "provenance.json"
        if a.only and old.exists():  # keep the other representation's record
            other = "maceoff_large_randinit" if a.only == "rdkit" else "rdkit_descriptors"
            prev = json.loads(old.read_text()).get("extra", {})
            if other in prev:
                info[other] = prev[other]
        if a.only in (None, "rdkit"):
            X, cols, removed, logged = rdkit_descriptors(smiles)
            np.save(emb_dir / "rdkit_descriptors_embeddings.npy", X)
            info["rdkit_descriptors"] = {"n_columns": len(cols), "columns": cols,
                                         "removed_columns": removed,
                                         "log1p_columns": logged,
                                         "log_range_ratio": LOG_RANGE_RATIO}
            print(f"{ds}: rdkit_descriptors {X.shape} (removed {len(removed)} columns, "
                  f"log1p {logged})")
        if a.only in (None, "mace"):
            X = mace_randinit(smiles)
            np.save(emb_dir / "maceoff_large_randinit_embeddings.npy", X)
            info["maceoff_large_randinit"] = {"shape": list(X.shape), "weight_seed": 0,
                                              "method": "per-tensor N(mean, sd) resampling"}
            print(f"{ds}: maceoff_large_randinit {X.shape}")
        write_provenance(emb_dir / "baselines", extra=info)


if __name__ == "__main__":
    main()
