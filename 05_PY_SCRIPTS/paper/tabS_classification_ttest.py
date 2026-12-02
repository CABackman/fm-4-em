"""ESI table: each representation compared with the best one, classification (was Table S.10).

Per class scheme, the representation with the highest mean head-averaged balanced accuracy
is the reference. Every other representation is compared with it, paired by split, using
the corrected resampled t-test (one-sided, H1: lower balanced accuracy than the best), with
Holm adjustment over the six comparisons within each scheme. These are the tests behind the
underlining in tab_classification_balanced_accuracy.

    python 05_PY_SCRIPTS/paper/tabS_classification_ttest.py
Writes figures/esi/tabS_classification_ttest.tex and .csv
"""
from pathlib import Path

import pandas as pd

import common as C

NAME = Path(__file__).stem

df = C.load_classification()
note = C.coverage(df, C.SCHEMES, C.CLS_HEADS, "classification")

avg = C.head_averaged(df, ["balanced_accuracy"], C.CLS_HEADS)
tests = (C.compare_to_best(avg, "balanced_accuracy", lower_is_better=False) if len(avg)
         else pd.DataFrame(columns=["dataset"]))

caption = (r"Comparison of each representation with the best representation (highest mean balanced accuracy) "
           r"for each classification scheme. Balanced accuracy is averaged over the six heads within each split. "
           r"Diff.: mean per-split difference (best \(-\) other). \(t\), \(p\): corrected resampled \(t\)-test, "
           r"one-sided; \(p_\mathrm{Holm}\): Holm-adjusted within each scheme. Worse: \(p_\mathrm{Holm} < 0.05\).")
header = (r"\textbf{Scheme} & \textbf{Best} & \textbf{Compared} & \textbf{Splits} & \textbf{Best BAcc} & "
          r"\textbf{Other BAcc} & \textbf{Diff.} & \(\mathbf{t}\) & \(\mathbf{p}\) & "
          r"\(\mathbf{p_{Holm}}\) & \textbf{Worse}")
tex = C.longtable("lllrrrrrrrl", header, C.ttest_rows(tests, C.SCHEMES, 3), caption, NAME)
C.write(NAME, C.ESI, tex, tests.rename(columns={"dataset": "scheme"}), note)
