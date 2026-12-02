"""Smoke-test the fm4em-cpu environment.

Imports every representation used in the paper and computes it for a few
molecules from the CD dataset, then compares against the stored embeddings in
02_EMBEDDINGS/CD/ so we know the env reproduces the published features.

Run from the repo root:
    conda run -n fm4em-cpu python env/verify_env.py [--n 3] [--skip-mace]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from modules.provenance import collect_provenance  # noqa: E402


def compare(name: str, new: np.ndarray, stored_path: Path, idx: list[int]) -> dict:
    new = np.asarray(new, dtype=np.float64)
    row = {"representation": name, "shape": list(new.shape)}
    if stored_path.exists():
        ref = np.load(stored_path)[idx].astype(np.float64)
        row["stored_shape"] = list(ref.shape)
        if ref.shape == new.shape:
            row["max_abs_diff"] = float(np.max(np.abs(ref - new)))
            row["allclose_1e-4"] = bool(np.allclose(ref, new, atol=1e-4, rtol=1e-4))
    else:
        row["stored"] = "missing"
    return row


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=3, help="molecules to embed")
    ap.add_argument("--skip-mace", action="store_true")
    args = ap.parse_args()

    df = pd.read_csv(REPO_ROOT / "01_DATASETS/CD/CD.csv")
    idx = list(range(args.n))
    smiles = df["SMILES"].iloc[idx].tolist()
    emb_dir = REPO_ROOT / "02_EMBEDDINGS/CD"
    results = []

    # Morgan / ECFP4 (same call as 06_NOTEBOOKS/02_get_embeddings.ipynb)
    from rdkit import Chem
    from rdkit.Chem import rdFingerprintGenerator

    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    fps = np.array([gen.GetFingerprintAsNumPy(Chem.MolFromSmiles(s)) for s in smiles])
    results.append(compare("morgan", fps, emb_dir / "morgan_fps_embeddings.npy", idx))

    # Hand-crafted (Quayle) descriptors: import check only; the stored matrix is
    # post-processed in 01_preprocess+splits.ipynb so it is not compared here.
    from modules.HQ_featureextractor import chemdescriptor  # noqa: F401

    results.append({"representation": "hq_descriptors", "import": "ok"})

    # CheMeleon. Embeddings stored before the loading fix (fix-chemeleon-loading)
    # came from a randomly initialised MPNN, so they will not match until regenerated.
    t = time.time()
    from modules.chemeleon_embds import chemeleon_embedding

    che = chemeleon_embedding(smiles, None, ckpt_path=str(REPO_ROOT / "04_FM_CPS/chemeleon_mp.pt"))
    r = compare("chemeleon", che, emb_dir / "chemeleon_embeddings.npy", idx)
    r["seconds"] = round(time.time() - t, 1)
    results.append(r)

    # MolCLR
    t = time.time()
    from modules.molclr_embds import mol_clr_embed

    mol = mol_clr_embed(smiles, ckpt_path="04_FM_CPS/MolCLR/ckpt/pretrained_gin/checkpoints/model.pth")
    r = compare("molclr", mol.numpy(), emb_dir / "molclr_embeddings.npy", idx)
    r["seconds"] = round(time.time() - t, 1)
    results.append(r)

    # MACE-OFF (large, 1 conformer, as in the paper)
    if not args.skip_mace:
        t = time.time()
        from modules.maceoff_embds import generate_maceoff_embedding

        mace, failed = generate_maceoff_embedding(smiles, model_size="large", num_confs=1)
        r = compare("maceoff_large", mace, emb_dir / "maceoff_large_embeddings.npy", idx)
        r["failed"] = failed
        r["seconds"] = round(time.time() - t, 1)
        results.append(r)

    # Prediction heads
    import lightgbm  # noqa: F401
    import sklearn  # noqa: F401
    import xgboost  # noqa: F401
    from modules.linreg import fit_linear_model_with_fixed_split  # noqa: F401
    from modules.mlp_tuning import tune_mlp_with_fixed_split  # noqa: F401
    from modules.random_forest import fit_random_forest_with_fixed_split  # noqa: F401

    results.append({"representation": "heads (linear/rf/xgb/mlp/lgbm)", "import": "ok"})

    prov = collect_provenance()
    print(json.dumps({"results": results, "provenance": prov}, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
