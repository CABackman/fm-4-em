"""Collect every run's summary.json into tidy tables.

    python 05_PY_SCRIPTS/collect_results.py [--out 07_OUTPUTS]

Writes to <out>/results/:
  runs.csv         one row per run: task, dataset/scheme, embedding, model, split,
                   split type, seed, n_train, n_test, test metrics, CV mean/SD
  cv_folds.csv     one row per run and CV fold (score of the selected
                   hyper-parameters on that fold)
  pooled.csv       regression only: metrics on the test predictions of all splits
                   of one type pooled together (per dataset/embedding/model)
  predictions.csv  every test prediction with its mol_id
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

REPO_ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="07_OUTPUTS")
    a = ap.parse_args()
    root = REPO_ROOT / a.out

    runs, folds, preds = [], [], []
    for p in sorted(root.glob("regression/*/*/*/*/seed=*/summary.json")) + \
            sorted(root.glob("classification/*/*/*/random_seed*/summary.json")):
        s = json.loads(p.read_text())
        task = s.get("task", "regression" if "regression" in p.parts else "classification")
        group = s.get("dataset") if task == "regression" else s.get("classification")
        split = s.get("split")
        row = {"task": task, "dataset": group, "embedding": s["embedding"], "model": s["model"],
               "split": split, "split_type": "cluster" if str(split).startswith("cluster") else "random",
               "seed": s.get("seed"), "n_train": s.get("n_train"), "n_test": s.get("n_test"),
               "fit_seconds": s.get("fit_seconds", s.get("duration_seconds"))}
        row.update({f"test_{k}": v for k, v in (s.get("test_metrics") or {}).items()
                    if isinstance(v, (int, float))})
        cv = s.get("cv") or {}
        fs = cv.get("fold_scores") or []
        if fs:
            row.update({"cv_metric": cv.get("metric"), "cv_mean": float(np.mean(fs)),
                        "cv_sd": float(np.std(fs))})
            folds += [{**{k: row[k] for k in ("task", "dataset", "embedding", "model", "split", "seed")},
                       "fold": i, "metric": cv.get("metric"), "score": v} for i, v in enumerate(fs)]
        runs.append(row)
        tp = s.get("test_predictions")
        if tp:
            preds.append(pd.DataFrame({**{k: row[k] for k in ("task", "dataset", "embedding", "model",
                                                              "split", "split_type", "seed")},
                                       "mol_id": tp["mol_id"], "y_true": tp["y_true"],
                                       "y_pred": tp["y_pred"]}))

    out = root / "results"
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(runs).to_csv(out / "runs.csv", index=False)
    pd.DataFrame(folds).to_csv(out / "cv_folds.csv", index=False)
    if preds:
        P = pd.concat(preds, ignore_index=True)
        P.to_csv(out / "predictions.csv", index=False)
        reg = P[P["task"] == "regression"]
        pooled = []
        for key, g in reg.groupby(["dataset", "embedding", "model", "split_type"]):
            pooled.append(dict(zip(["dataset", "embedding", "model", "split_type"], key),
                               n_predictions=len(g), n_splits=g["split"].nunique(),
                               MAE=mean_absolute_error(g.y_true, g.y_pred),
                               RMSE=float(np.sqrt(mean_squared_error(g.y_true, g.y_pred))),
                               R2=r2_score(g.y_true, g.y_pred)))
        pd.DataFrame(pooled).to_csv(out / "pooled.csv", index=False)
    print(f"{len(runs)} runs collected -> {out}")


if __name__ == "__main__":
    main()
