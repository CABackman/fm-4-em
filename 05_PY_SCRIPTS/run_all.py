"""Run the whole training grid locally on the VM (replaces the SGE array scripts).

Each task is one call of run_model_train.py (regression) or
run_classification_model_train.py (classification), run single-threaded in a
pool of --workers processes. A task counts as done once its summary.json exists,
so the runner can be stopped and restarted at any time and only does what is
missing.

    python 05_PY_SCRIPTS/run_all.py --dry-run              # list/count tasks
    python 05_PY_SCRIPTS/run_all.py --workers 4            # run everything
    python 05_PY_SCRIPTS/run_all.py --task regression --datasets CD --n-random 2 --n-cluster 2

Progress: 07_OUTPUTS/run_all.log (one line per finished task, with ETA);
per-task stdout/stderr: 07_OUTPUTS/logs/<task-id>.log.
Collect results afterwards with 05_PY_SCRIPTS/collect_results.py.
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timedelta
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable

REG_DATASETS = ["CD", "HOF", "IS"]
REG_MODELS = ["linear", "rf", "xgboost", "mlp"]
CLS_SCHEMES = ["binary", "tertiary", "quaternary", "quinary"]
CLS_MODELS = ["svc", "logreg", "rf", "lightgbm", "bayes", "xgboost"]
EMBEDDINGS = ["hq_descriptor", "chemeleon", "molclr", "maceoff_large", "morgan_fps",
              "maceoff_large_randinit", "rdkit_descriptors"]


def split_names(dataset: str, n_random: int, n_cluster: int) -> list[str]:
    man = json.loads((REPO_ROOT / f"01_DATASETS/{dataset}/splits_manifest.json").read_text())
    rnd = [s["name"] for s in man["splits"] if s["type"] == "random"][:n_random]
    clu = [s["name"] for s in man["splits"] if s["type"] == "cluster"][:n_cluster]
    return rnd + clu


def build_tasks(a: argparse.Namespace) -> list[dict]:
    tasks = []
    if a.task in ("regression", "all"):
        for ds, emb, model, seed in itertools.product(a.datasets, a.embeddings, a.models, a.seeds):
            if not (REPO_ROOT / f"02_EMBEDDINGS/{ds}/{emb}_embeddings.npy").exists():
                continue
            for split in split_names(ds, a.n_random, a.n_cluster):
                out = REPO_ROOT / a.out / "regression" / ds / emb / model / split / f"seed={seed}"
                tasks.append({
                    "id": f"reg_{ds}_{emb}_{model}_{split}_s{seed}", "out": out,
                    "cmd": [PY, "05_PY_SCRIPTS/run_model_train.py", "--dataset", ds,
                            "--embedding", emb, "--model", model, "--split", split,
                            "--seed", str(seed), "--output_dir", f"{a.out}/regression"]})
    if a.task in ("classification", "all"):
        n_cls = a.n_cls_splits if a.n_cls_splits is not None else a.n_random
        for scheme, emb, model, s in itertools.product(a.schemes, a.embeddings, a.cls_models,
                                                       range(n_cls)):
            if not (REPO_ROOT / f"08_CLASSIFICATION/02_EMBEDDINGS/{emb}_embeddings.npy").exists():
                continue
            out = REPO_ROOT / a.out / "classification" / scheme / emb / model / f"random_seed{s}"
            tasks.append({
                "id": f"cls_{scheme}_{emb}_{model}_seed{s}", "out": out,
                "cmd": [PY, "05_PY_SCRIPTS/run_classification_model_train.py", "--model", model,
                        "--classification", scheme, "--embedding", emb, "--seed", str(s),
                        "--n_jobs", "1", "--output_dir", f"{a.out}/classification"]})
    return tasks


def run_task(task: dict, log_dir: str) -> tuple[str, int, float]:
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               NUMEXPR_NUM_THREADS="1", FM4EM_N_JOBS="1", PYTHONUNBUFFERED="1")
    t0 = time.time()
    with open(Path(log_dir) / f"{task['id']}.log", "w") as fh:
        rc = subprocess.run(task["cmd"], cwd=REPO_ROOT, env=env, stdout=fh,
                            stderr=subprocess.STDOUT).returncode
    return task["id"], rc, time.time() - t0


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", choices=["regression", "classification", "all"], default="all")
    ap.add_argument("--datasets", nargs="+", default=REG_DATASETS)
    ap.add_argument("--embeddings", nargs="+", default=EMBEDDINGS)
    ap.add_argument("--models", nargs="+", default=REG_MODELS, help="regression heads")
    ap.add_argument("--cls-models", nargs="+", default=CLS_MODELS)
    ap.add_argument("--schemes", nargs="+", default=CLS_SCHEMES)
    ap.add_argument("--seeds", nargs="+", type=int, default=[0], help="model seeds (regression)")
    ap.add_argument("--n-random", type=int, default=25)
    ap.add_argument("--n-cluster", type=int, default=25)
    ap.add_argument("--n-cls-splits", type=int, default=None, help="default: same as --n-random")
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--out", default="07_OUTPUTS")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    tasks = build_tasks(a)
    todo = [t for t in tasks if not (t["out"] / "summary.json").exists()]
    print(f"{len(tasks)} tasks in grid, {len(tasks) - len(todo)} already done, {len(todo)} to run")
    if a.dry_run:
        for t in todo[:20]:
            print("  ", t["id"])
        return

    log_dir = REPO_ROOT / a.out / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    progress = REPO_ROOT / a.out / "run_all.log"
    t_start, done, failed = time.time(), 0, 0
    with progress.open("a") as plog, ProcessPoolExecutor(max_workers=a.workers) as pool:
        plog.write(f"{datetime.now():%F %T} START {len(todo)} tasks, {a.workers} workers\n")
        plog.flush()
        futs = {pool.submit(run_task, t, str(log_dir)): t for t in todo}
        for fut in as_completed(futs):
            tid, rc, secs = fut.result()
            done += 1
            failed += rc != 0
            elapsed = time.time() - t_start
            eta = timedelta(seconds=int(elapsed / done * (len(todo) - done)))
            line = (f"{datetime.now():%F %T} [{done}/{len(todo)}] {'OK  ' if rc == 0 else 'FAIL'} "
                    f"{tid} ({secs:.0f}s)  failed={failed}  eta={eta}")
            plog.write(line + "\n")
            plog.flush()
            print(line, flush=True)
        plog.write(f"{datetime.now():%F %T} END done={done} failed={failed}\n")


if __name__ == "__main__":
    main()
