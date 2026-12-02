"""Main-text table: balanced accuracy per representation and class scheme (was Table 8).

For each split, balanced accuracy is averaged over the six classification heads; the table
gives the mean (SD) over the 25 stratified random splits. Bold = best mean. Underlined =
not significantly worse than the best (corrected resampled t-test, one-sided, Holm-adjusted
within each scheme, p < 0.05; details in tabS_classification_ttest).

    python 05_PY_SCRIPTS/paper/tab_classification_balanced_accuracy.py
Writes figures/main/tab_classification_balanced_accuracy.tex and .csv
"""
from pathlib import Path

import common as C

NAME = Path(__file__).stem

df = C.load_classification()
note = C.coverage(df, C.SCHEMES, C.CLS_HEADS, "classification")

avg = C.head_averaged(df, ["balanced_accuracy"], C.CLS_HEADS)
summ = (avg.groupby(["dataset", "embedding"])
           .agg(BA_mean=("balanced_accuracy", "mean"), BA_sd=("balanced_accuracy", "std"),
                n_splits=("split", "nunique"))
           .reset_index())
if len(avg):
    tests = C.compare_to_best(avg, "balanced_accuracy", lower_is_better=False)
    summ = summ.merge(tests[["dataset", "compared", "p_holm", "worse"]]
                      .rename(columns={"compared": "embedding"}), how="left")
else:
    summ["worse"] = None
summ = summ.rename(columns={"dataset": "scheme"})

lines = [r"\begin{table}[h]", r"\centering",
         r"\caption{Balanced accuracy for each representation and classification scheme, as mean (SD) over "
         r"the 25 stratified random splits. Within each split, balanced accuracy is averaged over the six "
         r"classification heads. Bold: best. Underlined: not significantly worse than the best representation "
         r"(corrected resampled \(t\)-test, Holm-adjusted, \(p < 0.05\)).}",
         rf"\label{{tab:{NAME}}}", r"\begin{tabular}{lcccc}", r"\hline",
         r"\textbf{Representation} & " + " & ".join(rf"\textbf{{{n}}}" for n in C.SCHEMES.values()) + r" \\",
         r"\hline"]
wide = {s: summ[summ.scheme == s].set_index("embedding").reindex(list(C.REPS)) for s in C.SCHEMES}
bests = {s: C.best(w["BA_mean"], False) for s, w in wide.items()}
partial_any = False
for emb, name in C.REPS.items():
    cells = []
    for s, w in wide.items():
        r = w.loc[emb]
        partial = r["n_splits"] < C.N_SPLITS
        partial_any |= partial
        tied = emb != bests[s] and r["worse"] == False  # noqa: E712 (NaN for the best)
        cells.append(C.mark(C.msd(r.BA_mean, r.BA_sd, 3), emb == bests[s], tied, partial))
    lines.append(f"{name} & " + " & ".join(cells) + r" \\")
lines += [r"\hline", r"\end{tabular}"]
if partial_any:
    lines.append(r"\par\footnotesize" + C.PARTIAL_NOTE)
lines.append(r"\end{table}")

C.write(NAME, C.MAIN, "\n".join(lines) + "\n", summ, note)
