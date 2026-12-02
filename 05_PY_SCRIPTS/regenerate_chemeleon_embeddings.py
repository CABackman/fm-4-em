"""Regenerate CheMeleon embeddings with the fixed checkpoint loader.

Uses exactly the same SMILES lists and row order as the notebooks that
produced the original files:
- 06_NOTEBOOKS/02_get_embeddings.ipynb: 01_DATASETS/<name>/<name>.csv, column SMILES
- 08_CLASSIFICATION/01_IS_classification_preprocessing.ipynb:
  08_CLASSIFICATION/01_DATASETS/combined_IS_dataset.csv, column canonical_SMILES

Writes <out>/chemeleon_embeddings.npy and a provenance.json next to it.

    python 05_PY_SCRIPTS/regenerate_chemeleon_embeddings.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from modules.chemeleon_embds import chemeleon_embedding  # noqa: E402
from modules.provenance import write_provenance  # noqa: E402

JOBS = [
    (f"01_DATASETS/{name}/{name}.csv", "SMILES", f"02_EMBEDDINGS/{name}")
    for name in ("CD", "HOF", "IS")
] + [
    (
        "08_CLASSIFICATION/01_DATASETS/combined_IS_dataset.csv",
        "canonical_SMILES",
        "08_CLASSIFICATION/02_EMBEDDINGS",
    )
]


def main() -> None:
    for csv, col, out in JOBS:
        smiles = pd.read_csv(REPO_ROOT / csv)[col].tolist()
        emb = chemeleon_embedding(smiles, None)
        assert emb.shape[0] == len(smiles) and np.isfinite(emb).all()
        out_dir = REPO_ROOT / out
        np.save(out_dir / "chemeleon_embeddings.npy", emb)
        write_provenance(
            out_dir,
            extra={"what": "chemeleon_embeddings.npy", "source": csv, "column": col,
                   "shape": list(emb.shape)},
        )
        print(f"{out}: {emb.shape}")


if __name__ == "__main__":
    main()
