"""Record what code and software produced a run.

Call ``write_provenance(outdir)`` once per run. It writes ``provenance.json``
next to the run's outputs with:

- git commit, branch, and whether the working tree had uncommitted changes
- python version, conda env, hostname, command line, timestamp
- versions of every package that can affect results

It never raises: if git or a package is unavailable, that field is recorded as
``None`` so a missing provenance detail cannot kill a training job.
"""

from __future__ import annotations

import json
import os
import platform
import socket
import subprocess
import sys
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]

# Distribution names (as pip/conda know them) whose versions matter for results.
TRACKED_PACKAGES = (
    "numpy",
    "pandas",
    "scipy",
    "scikit-learn",
    "xgboost",
    "lightgbm",
    "hyperopt",
    "rdkit",
    "torch",
    "torch-geometric",
    "chemprop",
    "lightning",
    "mace-torch",
    "e3nn",
    "ase",
    "statsmodels",
)


def _git(*args: str) -> str | None:
    try:
        out = subprocess.run(
            ["git", "-C", str(REPO_ROOT), *args],
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        )
        return out.stdout.strip()
    except Exception:
        return None


def _version(dist: str) -> str | None:
    try:
        return metadata.version(dist)
    except metadata.PackageNotFoundError:
        return None


def collect_provenance(extra: dict[str, Any] | None = None) -> dict[str, Any]:
    """Return a JSON-serialisable dict describing the current run environment."""
    status = _git("status", "--porcelain", "--untracked-files=no")
    info: dict[str, Any] = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git": {
            "commit": _git("rev-parse", "HEAD"),
            "branch": _git("rev-parse", "--abbrev-ref", "HEAD"),
            "dirty": None if status is None else bool(status),
        },
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "hostname": socket.gethostname(),
        "conda_env": os.environ.get("CONDA_DEFAULT_ENV"),
        "conda_prefix": os.environ.get("CONDA_PREFIX") or sys.prefix,
        "argv": sys.argv,
        "packages": {name: _version(name) for name in TRACKED_PACKAGES},
    }
    try:
        import torch

        info["torch_cuda_available"] = bool(torch.cuda.is_available())
        info["torch_num_threads"] = torch.get_num_threads()
    except Exception:
        pass
    if extra:
        info["extra"] = extra
    return info


def write_provenance(
    outdir: str | os.PathLike, extra: dict[str, Any] | None = None
) -> Path | None:
    """Write ``provenance.json`` into ``outdir``. Returns the path, or None on failure."""
    try:
        path = Path(outdir) / "provenance.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(collect_provenance(extra), indent=2, default=str))
        return path
    except Exception as exc:  # provenance must never break a run
        print(f"[provenance] could not write provenance: {exc}", file=sys.stderr)
        return None


if __name__ == "__main__":
    print(json.dumps(collect_provenance(), indent=2, default=str))
