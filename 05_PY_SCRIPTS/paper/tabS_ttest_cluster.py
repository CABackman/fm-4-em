"""ESI table: each representation compared with the best one, cluster splits (was Table S.8).

Per dataset, the representation with the lowest mean head-averaged RMSE is the reference.
Every other representation is compared with it, paired by split, using the corrected
resampled t-test (Nadeau and Bengio 2003; one-sided, H1: the other representation has
higher RMSE). p-values are Holm-adjusted over the six comparisons within each dataset.
These are the tests behind the underlining in tab_regression_cluster.

    python 05_PY_SCRIPTS/paper/tabS_ttest_cluster.py
Writes figures/esi/tabS_ttest_cluster.tex and .csv
"""
from pathlib import Path

import common as C

NAME = Path(__file__).stem
SPLIT = "cluster"

df = C.load_regression()
df = df[df["split_type"] == SPLIT]
note = C.coverage(df, C.DATASETS, C.REG_HEADS, f"regression, {SPLIT} splits")

avg = C.head_averaged(df, ["RMSE"], C.REG_HEADS)
tests = C.compare_to_best(avg, "RMSE", lower_is_better=True)

caption = (r"Comparison of each representation with the best representation (lowest mean RMSE) for each "
           r"dataset, cluster splits. RMSE is averaged over the four prediction heads within each split. "
           r"Diff.: mean per-split RMSE difference (other \(-\) best). \(t\), \(p\): corrected resampled "
           r"\(t\)-test, one-sided; \(p_\mathrm{Holm}\): Holm-adjusted within each dataset. "
           r"Worse: \(p_\mathrm{Holm} < 0.05\).")
header = (r"\textbf{Dataset} & \textbf{Best} & \textbf{Compared} & \textbf{Splits} & \textbf{Best RMSE} & "
          r"\textbf{Other RMSE} & \textbf{Diff.} & \(\mathbf{t}\) & \(\mathbf{p}\) & "
          r"\(\mathbf{p_{Holm}}\) & \textbf{Worse}")
tex = C.longtable("lllrrrrrrrl", header, C.ttest_rows(tests, C.DATASETS, C.DIGITS), caption, NAME)
C.write(NAME, C.ESI, tex, tests, note)
