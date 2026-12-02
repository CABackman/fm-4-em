"""Compute every representation for the cleaned datasets, on one molecule set.

For each dataset CSV written by build_datasets.py, computes Morgan (ECFP4),
Quayle descriptors, CheMeleon, MolCLR and MACE-OFF (large, 1 conformer). A
molecule is kept only if every representation succeeds and is finite, so all
representations always cover exactly the same molecules in the same order.
Failures are removed from the dataset CSV and appended to the cleaning log
(step "representation_failed") with the representation and error.

    python 05_PY_SCRIPTS/compute_embeddings.py                 # all datasets
    python 05_PY_SCRIPTS/compute_embeddings.py --datasets CD   # one dataset
"""

from __future__ import annotations

import argparse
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
FILE_NAMES = {
    "morgan": "morgan_fps_embeddings.npy",
    "hq_descriptor": "hq_descriptor_embeddings.npy",
    "chemeleon": "chemeleon_embeddings.npy",
    "molclr": "molclr_embeddings.npy",
    "maceoff_large": "maceoff_large_embeddings.npy",
}


def _per_molecule(fn, smiles: list[str]) -> tuple[list, dict[int, str]]:
    """Apply fn to each SMILES, collecting failures instead of raising."""
    out, failed = [], {}
    for i, s in enumerate(smiles):
        try:
            out.append(np.asarray(fn(s), dtype=np.float64).ravel())
        except Exception as exc:  # noqa: BLE001
            out.append(None)
            failed[i] = f"{type(exc).__name__}: {exc}"
    return out, failed


def _stack(rows: list, n_dim: int | None = None) -> np.ndarray:
    n_dim = n_dim or next(len(r) for r in rows if r is not None)
    return np.vstack([r if r is not None else np.full(n_dim, np.nan) for r in rows])


def compute_all(smiles: list[str]) -> tuple[dict[str, np.ndarray], dict[str, dict[int, str]]]:
    from rdkit import Chem
    from rdkit.Chem import rdFingerprintGenerator

    from modules.chemeleon_embds import chemeleon_embedding
    from modules.HQ_featureextractor import chemdescriptor
    from modules.maceoff_embds import generate_maceoff_embedding
    from modules.molclr_embds import mol_clr_embed

    reps, fails = {}, {}

    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    rows, fails["morgan"] = _per_molecule(
        lambda s: gen.GetFingerprintAsNumPy(Chem.MolFromSmiles(s)), smiles)
    reps["morgan"] = _stack(rows).astype(np.int64, copy=False) if not fails["morgan"] else _stack(rows)

    rows, fails["hq_descriptor"] = _per_molecule(
        lambda s: list(chemdescriptor(s).values()), smiles)
    reps["hq_descriptor"] = _stack(rows)

    # Batched models: failures make the whole batch fail, so fall back to
    # per-molecule calls only if the batch raises.
    for name, fn in [
        ("chemeleon", lambda smi: chemeleon_embedding(smi, None)),
        ("molclr", lambda smi: mol_clr_embed(
            smi, ckpt_path="04_FM_CPS/MolCLR/ckpt/pretrained_gin/checkpoints/model.pth").numpy()),
    ]:
        try:
            reps[name], fails[name] = np.asarray(fn(smiles), dtype=np.float64), {}
        except Exception:  # noqa: BLE001
            rows, fails[name] = _per_molecule(lambda s: fn([s])[0], smiles)
            reps[name] = _stack(rows)

    emb, failed_idx = generate_maceoff_embedding(smiles, model_size="large", num_confs=1)
    emb = np.asarray(emb, dtype=np.float64)
    full = np.full((len(smiles), emb.shape[1]), np.nan)
    ok = [i for i in range(len(smiles)) if i not in set(failed_idx)]
    full[ok] = emb
    reps["maceoff_large"] = full
    fails["maceoff_large"] = {i: "no conformer / MACE-OFF descriptor failed" for i in failed_idx}

    for name, arr in reps.items():  # non-finite values count as failures too
        for i in np.where(~np.isfinite(arr).all(axis=1))[0]:
            fails[name].setdefault(int(i), "non-finite values")
    return reps, fails


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=list(DATASETS))
    ap.add_argument("--root", type=Path, default=REPO_ROOT,
                    help="where the dataset CSVs live and outputs go")
    args = ap.parse_args()
    log_path = args.root / "01_DATASETS/cleaning/dropped_records.csv"

    for ds in args.datasets:
        csv_rel, emb_rel = DATASETS[ds]
        csv_path, emb_dir = args.root / csv_rel, args.root / emb_rel
        df = pd.read_csv(csv_path)
        smiles = df["SMILES"].tolist()
        reps, fails = compute_all(smiles)

        bad = sorted({i for f in fails.values() for i in f})
        keep = np.setdiff1d(np.arange(len(df)), bad)
        if bad:
            reasons = ["; ".join(f"{rep}: {f[i]}" for rep, f in fails.items() if i in f) for i in bad]
            new = pd.DataFrame({
                "dataset": ds, "source": df.loc[bad, "sources"].values if "sources" in df else "",
                "source_row": None, "smiles": df.loc[bad, "SMILES"].values,
                "mol_id": df.loc[bad, "mol_id"].values, "step": "representation_failed",
                "reason": reasons,
            })
            if log_path.exists():
                new = pd.concat([pd.read_csv(log_path), new], ignore_index=True)
            new.to_csv(log_path, index=False)
            df.iloc[keep].to_csv(csv_path, index=False)

        emb_dir.mkdir(parents=True, exist_ok=True)
        for name, arr in reps.items():
            arr = arr[keep]
            if name == "morgan":
                arr = arr.astype(np.int64)
            elif name in ("chemeleon", "molclr"):
                arr = arr.astype(np.float32)
            np.save(emb_dir / FILE_NAMES[name], arr)
        write_provenance(emb_dir, extra={"dataset_csv": csv_rel, "n_molecules": int(len(keep)),
                                         "dropped": {rep: len(f) for rep, f in fails.items()}})
        md = args.root / "01_DATASETS/cleaning/cleaning_counts.md"
        if md.exists():
            with md.open("a") as fh:
                fh.write(f"\n{ds}: {len(bad)} molecule(s) removed because a representation "
                         f"failed ({ {rep: len(f) for rep, f in fails.items() if f} }); "
                         f"final set used for every representation: {len(keep)} molecules.\n")
        print(f"{ds}: {len(keep)} molecules kept, {len(bad)} dropped "
              f"({ {rep: len(f) for rep, f in fails.items() if f} })")


if __name__ == "__main__":
    main()
