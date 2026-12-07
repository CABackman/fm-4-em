"""Main-text table: number of molecules in each of the ten clusters (was Table 3,
tab:clustering_statistics).

    python 05_PY_SCRIPTS/paper/tab_cluster_sizes.py
Writes figures/main/tab_cluster_sizes.tex and .csv
"""
from pathlib import Path

import numpy as np
import pandas as pd

import common as C

NAME = Path(__file__).stem

T = pd.DataFrame({ds: np.bincount(np.load(C.ROOT / f"01_DATASETS/{ds}/cluster_labels.npy"))
                  for ds in C.DATASETS}).T
k = T.shape[1]

lines = [r"\begin{table}[h!]", r"\centering",
         rf"\caption{{The number of molecules in each of the {k} clusters for the \(\rho_{{cryst}}\), HOF, and IS datasets.}}",
         rf"\label{{tab:{NAME}}}", r"{\setlength{\tabcolsep}{4pt}", r"\begin{tabular}{l" + "c" * k + "|c}", r"\hline",
         r"\textbf{Target} & " + " & ".join(rf"\textbf{{{c}}}" for c in range(k)) + r" & \textbf{Total} \\", r"\hline"]
lines += [f"{C.DATASETS[ds]} & " + " & ".join(map(str, row)) + f" & {row.sum()} \\\\" for ds, row in T.iterrows()]
lines += [r"\hline", r"\end{tabular}}", r"\end{table}"]
C.write(NAME, C.MAIN, "\n".join(lines) + "\n", T.rename_axis("dataset").reset_index())
