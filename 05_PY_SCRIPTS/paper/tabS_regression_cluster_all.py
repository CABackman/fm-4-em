"""ESI table: regression results for every representation and prediction head, random
splits (was Tables S.1-S.3, now one long table).

Mean (SD) over the 25 cluster splits of test RMSE, MAE and R2, plus RMSE and R2 computed
over the pooled test predictions of all 25 splits (cluster test sets differ in size).
Bold = best value for that dataset and head.

    python 05_PY_SCRIPTS/paper/tabS_regression_cluster_all.py
Writes figures/esi/tabS_regression_cluster_all.tex and .csv
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import r2_score

import common as C

NAME = Path(__file__).stem
SPLIT = "cluster"
METRICS = {"RMSE": True, "MAE": True, "R2": False}  # metric: lower is better

df, preds = C.load_regression(predictions=True)
df, preds = df[df["split_type"] == SPLIT], preds[preds["split_type"] == SPLIT]
note = C.coverage(df, C.DATASETS, C.REG_HEADS, f"regression, {SPLIT} splits")

summ = (df.groupby(["dataset", "model", "embedding"])[list(METRICS)].agg(["mean", "std"]))
summ.columns = [f"{m}_{s.replace('std', 'sd')}" for m, s in summ.columns]
summ["n_splits"] = df.groupby(["dataset", "model", "embedding"]).size()
summ = summ.reset_index()


def pooled_metrics(g):
    return pd.Series({"RMSE_pooled": np.sqrt(np.mean((g.y_true - g.y_pred) ** 2)),
                      "R2_pooled": r2_score(g.y_true, g.y_pred)})


pooled = preds.groupby(["dataset", "model", "embedding"])[["y_true", "y_pred"]].apply(pooled_metrics)
summ = summ.merge(pooled.reset_index(), how="left")

rows = []
for ds, dname in C.DATASETS.items():
    for head, hname in C.REG_HEADS.items():
        d = summ[(summ.dataset == ds) & (summ.model == head)].set_index("embedding").reindex(list(C.REPS))
        b = {m: C.best(d[f"{m}_mean"], low) for m, low in METRICS.items()}
        bp = {m: C.best(d[f"{m}_pooled"], m == "RMSE") for m in ("RMSE", "R2")}
        for i, (emb, name) in enumerate(C.REPS.items()):
            r = d.loc[emb]
            cells = [C.mark(C.msd(r[f"{m}_mean"], r[f"{m}_sd"], 3 if m == "R2" else C.DIGITS[ds]),
                            emb == b[m], partial=(m == "RMSE" and r.n_splits < C.N_SPLITS))
                     for m in METRICS]
            cells += [C.mark("--" if pd.isna(r[f"{m}_pooled"]) else f"{r[f'{m}_pooled']:.{3 if m == 'R2' else C.DIGITS[ds]}f}",
                             emb == bp[m]) for m in ("RMSE", "R2")]
            rows.append(f"{dname if i == 0 and head == 'linear' else ''} & {hname if i == 0 else ''} & "
                        f"{name} & " + " & ".join(cells) + r" \\")
        rows.append(r"\hline")

caption = (r"Test-set RMSE, MAE and \(R^2\) for every representation and prediction head over the 25 cluster "
           r"splits, as mean (SD) over splits, and RMSE and \(R^2\) over the pooled test predictions of all splits. Bold: best for that dataset and head."
           + (C.PARTIAL_NOTE if (summ.n_splits < C.N_SPLITS).any() else ""))
header = (r"\textbf{Dataset} & \textbf{Head} & \textbf{Representation} & \textbf{RMSE} & \textbf{MAE} & "
          r"\(\mathbf{R^2}\) & \textbf{Pooled RMSE} & \textbf{Pooled} \(\mathbf{R^2}\)")
C.write(NAME, C.ESI, C.longtable("lllccccc", header, rows, caption, NAME), summ, note)
