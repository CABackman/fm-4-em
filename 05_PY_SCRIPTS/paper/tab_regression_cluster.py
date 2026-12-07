"""Main-text table: regression performance per representation, cluster splits (was Table 6).

Same layout as tab_regression_random.py, plus pooled metrics: because cluster test
sets differ in size (and content), RMSE and R2 are also computed once over the test
predictions of all 25 cluster splits pooled together (per head, then averaged over heads).
Bold = best mean. Underlined = not significantly worse than the best (corrected resampled
t-test on per-split head-averaged RMSE, Holm within each dataset, p < 0.05).

    python 05_PY_SCRIPTS/paper/tab_regression_cluster.py
Writes figures/main/tab_regression_cluster.tex and .csv
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import r2_score

import common as C

NAME = Path(__file__).stem
SPLIT = "cluster"

df, preds = C.load_regression(predictions=True)
df, preds = df[df["split_type"] == SPLIT], preds[preds["split_type"] == SPLIT]
note = C.coverage(df, C.DATASETS, C.REG_HEADS, f"regression, {SPLIT} splits")

avg = C.head_averaged(df, ["RMSE", "R2"], C.REG_HEADS)
summ = (avg.groupby(["dataset", "embedding"])
           .agg(RMSE_mean=("RMSE", "mean"), RMSE_sd=("RMSE", "std"),
                R2_mean=("R2", "mean"), R2_sd=("R2", "std"),
                n_splits=("split", "nunique"))
           .reset_index())

# pooled over all test predictions of a dataset x representation x head, then mean over heads
def pooled_metrics(g):
    return pd.Series({"RMSE_pooled": np.sqrt(np.mean((g.y_true - g.y_pred) ** 2)),
                      "R2_pooled": r2_score(g.y_true, g.y_pred)})


pooled = (preds.groupby(["dataset", "embedding", "model"])[["y_true", "y_pred"]].apply(pooled_metrics)
               .groupby(["dataset", "embedding"]).mean().reset_index())
summ = summ.merge(pooled, how="left")
tests = C.compare_to_best(avg, "RMSE", lower_is_better=True)
summ = summ.merge(tests[["dataset", "compared", "p_holm", "worse"]]
                  .rename(columns={"compared": "embedding"}), how="left")

lines = [r"\begin{table}[h]", r"\centering",
         r"\caption{Test-set RMSE and \(R^2\) for each representation over the 25 cluster splits "
         r"(test \emph{N} = " + C.test_sizes(SPLIT) + r" for \(\rho_{cryst}\), HOF and IS). "
         r"Mean: mean (SD) over splits of the metric averaged over the four prediction heads. "
         r"Pooled: metric computed over the test predictions of all 25 splits together, averaged over heads. "
         r"Bold: best. Underlined: mean RMSE not significantly worse than the best representation "
         r"(corrected resampled \(t\)-test, Holm-adjusted, \(p < 0.05\)).}",
         rf"\label{{tab:{NAME}}}", r"\begin{tabular}{llcccc}", r"\hline",
         r" & & \multicolumn{2}{c}{\textbf{Mean over splits}} & \multicolumn{2}{c}{\textbf{Pooled}} \\",
         r"\textbf{Dataset} & \textbf{Representation} & \textbf{RMSE} & \(\mathbf{R^2}\) "
         r"& \textbf{RMSE} & \(\mathbf{R^2}\) \\", r"\hline"]
partial_any = False
for ds, label in C.DATASETS.items():
    d = summ[summ["dataset"] == ds].set_index("embedding").reindex(list(C.REPS))
    b = {c: C.best(d[c], c.startswith("RMSE")) for c in ("RMSE_mean", "R2_mean", "RMSE_pooled", "R2_pooled")}
    first = True
    for emb, name in C.REPS.items():
        r = d.loc[emb]
        partial = r["n_splits"] < C.N_SPLITS
        partial_any |= partial
        tied = emb != b["RMSE_mean"] and r["worse"] == False  # noqa: E712 (NaN for the best)
        dg = C.DIGITS[ds]
        cells = [C.mark(C.msd(r.RMSE_mean, r.RMSE_sd, dg), emb == b["RMSE_mean"], tied, partial),
                 C.mark(C.msd(r.R2_mean, r.R2_sd, 3), emb == b["R2_mean"]),
                 C.mark("--" if np.isnan(r.RMSE_pooled) else f"{r.RMSE_pooled:.{dg}f}", emb == b["RMSE_pooled"]),
                 C.mark("--" if np.isnan(r.R2_pooled) else f"{r.R2_pooled:.3f}", emb == b["R2_pooled"])]
        lines.append(f"{label if first else ''} & {name} & " + " & ".join(cells) + r" \\")
        first = False
    lines.append(r"\hline")
lines += [r"\end{tabular}"]
if partial_any:
    lines.append(r"\par\footnotesize" + C.PARTIAL_NOTE)
lines.append(r"\end{table}")

C.write(NAME, C.MAIN, "\n".join(lines) + "\n", summ, note)
