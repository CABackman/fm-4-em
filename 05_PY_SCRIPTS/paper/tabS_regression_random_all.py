"""ESI table: regression results for every representation and prediction head, random
splits (was Tables S.1-S.3, now one long table).

Mean (SD) over the 25 random splits of test RMSE, MAE and R2. Bold = best value for that
dataset and head.

    python 05_PY_SCRIPTS/paper/tabS_regression_random_all.py
Writes figures/esi/tabS_regression_random_all.tex and .csv
"""
from pathlib import Path

import pandas as pd

import common as C

NAME = Path(__file__).stem
SPLIT = "random"
METRICS = {"RMSE": True, "MAE": True, "R2": False}  # metric: lower is better

df = C.load_regression()
df = df[df["split_type"] == SPLIT]
note = C.coverage(df, C.DATASETS, C.REG_HEADS, f"regression, {SPLIT} splits")

summ = (df.groupby(["dataset", "model", "embedding"])[list(METRICS)].agg(["mean", "std"]))
summ.columns = [f"{m}_{s.replace('std', 'sd')}" for m, s in summ.columns]
summ["n_splits"] = df.groupby(["dataset", "model", "embedding"]).size()
summ = summ.reset_index()

rows = []
for ds, dname in C.DATASETS.items():
    for head, hname in C.REG_HEADS.items():
        d = summ[(summ.dataset == ds) & (summ.model == head)].set_index("embedding").reindex(list(C.REPS))
        b = {m: C.best(d[f"{m}_mean"], low) for m, low in METRICS.items()}
        for i, (emb, name) in enumerate(C.REPS.items()):
            r = d.loc[emb]
            cells = [C.mark(C.msd(r[f"{m}_mean"], r[f"{m}_sd"], 3 if m == "R2" else C.DIGITS[ds]),
                            emb == b[m], partial=(m == "RMSE" and r.n_splits < C.N_SPLITS))
                     for m in METRICS]
            rows.append(f"{dname if i == 0 and head == 'linear' else ''} & {hname if i == 0 else ''} & "
                        f"{name} & " + " & ".join(cells) + r" \\")
        rows.append(r"\hline")

caption = (r"Test-set RMSE, MAE and \(R^2\) for every representation and prediction head over the 25 random "
           r"splits, as mean (SD) over splits. Bold: best for that dataset and head."
           + (C.PARTIAL_NOTE if (summ.n_splits < C.N_SPLITS).any() else ""))
header = (r"\textbf{Dataset} & \textbf{Head} & \textbf{Representation} & \textbf{RMSE} & \textbf{MAE} & "
          r"\(\mathbf{R^2}\)")
C.write(NAME, C.ESI, C.longtable("lllccc", header, rows, caption, NAME), summ, note)
