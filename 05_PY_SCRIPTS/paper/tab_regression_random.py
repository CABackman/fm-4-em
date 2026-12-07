"""Main-text table: regression performance per representation, random splits (was Table 4).

For each split, RMSE and R2 are averaged over the four prediction heads; the table gives
the mean (SD) of that value over the 25 random splits. Bold = best mean. Underlined =
not significantly worse than the best (corrected resampled t-test on the per-split
head-averaged RMSE, Holm-adjusted within each dataset, p < 0.05).

    python 05_PY_SCRIPTS/paper/tab_regression_random.py
Writes figures/main/tab_regression_random.tex and .csv
"""
from pathlib import Path

import common as C

NAME = Path(__file__).stem
SPLIT = "random"

df = C.load_regression()
df = df[df["split_type"] == SPLIT]
note = C.coverage(df, C.DATASETS, C.REG_HEADS, f"regression, {SPLIT} splits")

avg = C.head_averaged(df, ["RMSE", "R2"], C.REG_HEADS)
summ = (avg.groupby(["dataset", "embedding"])
           .agg(RMSE_mean=("RMSE", "mean"), RMSE_sd=("RMSE", "std"),
                R2_mean=("R2", "mean"), R2_sd=("R2", "std"),
                n_splits=("split", "nunique"), n_test=("n_test", "median"))
           .reset_index())
tests = C.compare_to_best(avg, "RMSE", lower_is_better=True)
summ = summ.merge(tests[["dataset", "compared", "p_holm", "worse"]]
                  .rename(columns={"compared": "embedding"}), how="left")

lines = [r"\begin{table}[h]", r"\centering",
         r"\caption{Mean test-set RMSE and \(R^2\) for each representation over the 25 random splits "
         r"(test \emph{N} = " + C.test_sizes(SPLIT) + r" for \(\rho_{cryst}\), HOF and IS), with standard deviations over splits in parentheses. "
         r"Within each split the metric is averaged over the four prediction heads. "
         r"Bold: best mean. Underlined: not significantly worse than the best representation "
         r"(corrected resampled \(t\)-test, Holm-adjusted, \(p < 0.05\)).}",
         rf"\label{{tab:{NAME}}}", r"\begin{tabular}{llcc}", r"\hline",
         r"\textbf{Dataset} & \textbf{Representation} & \textbf{RMSE} & \(\mathbf{R^2}\) \\", r"\hline"]
partial_any = False
for ds, label in C.DATASETS.items():
    d = summ[summ["dataset"] == ds].set_index("embedding").reindex(list(C.REPS))
    best_rmse, best_r2 = C.best(d["RMSE_mean"], True), C.best(d["R2_mean"], False)
    first = True
    for emb, name in C.REPS.items():
        r = d.loc[emb]
        partial = r["n_splits"] < C.N_SPLITS  # False for NaN (no runs)
        partial_any |= partial
        tied = emb != best_rmse and r["worse"] == False  # noqa: E712 (NaN for the best)
        rmse = C.mark(C.msd(r.RMSE_mean, r.RMSE_sd, C.DIGITS[ds]), emb == best_rmse, tied, partial)
        r2 = C.mark(C.msd(r.R2_mean, r.R2_sd, 3), emb == best_r2)
        lines.append(f"{label if first else ''} & {name} & {rmse} & {r2} \\\\")
        first = False
    lines.append(r"\hline")
lines += [r"\end{tabular}"]
if partial_any:
    lines.append(r"\par\footnotesize" + C.PARTIAL_NOTE)
lines.append(r"\end{table}")

C.write(NAME, C.MAIN, "\n".join(lines) + "\n", summ, note)
