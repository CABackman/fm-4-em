"""ESI table: held-out clusters and test size of each cluster split (tab:cluster_split_counts).

    python 05_PY_SCRIPTS/paper/tabS_cluster_split_counts.py
Writes figures/esi/tabS_cluster_split_counts.tex and .csv
"""
import json
from pathlib import Path

import pandas as pd

import common as C

NAME = Path(__file__).stem

man = {ds: json.loads((C.ROOT / f"01_DATASETS/{ds}/splits_manifest.json").read_text()) for ds in C.DATASETS}
rows = [{"dataset": ds, "split": s["name"], "held_out_clusters": " ".join(map(str, sorted(s["held_out_clusters"]))),
         "n_test": s["n_test"], "n_molecules": man[ds]["n_molecules"]}
        for ds in C.DATASETS for s in man[ds]["splits"] if s["type"] == "cluster"]
T = pd.DataFrame(rows)

lines = [r"\begin{table}[h]", r"\centering",
         r"\caption{Held-out clusters and test set size (\% of molecules) for each of the 25 cluster-based splits. "
         r"Cluster numbers refer to Table~\ref{tab:tab_cluster_sizes} and are separate for each dataset.}",
         rf"\label{{tab:{NAME}}}", r"{\setlength{\tabcolsep}{4pt}", r"\begin{tabular}{c ll ll ll}", r"\hline",
         " & " + " & ".join(rf"\multicolumn{{2}}{{c}}{{{C.DATASETS[ds]} (\emph{{N}} = {man[ds]['n_molecules']})}}"
                            for ds in C.DATASETS) + r" \\",
         r"\textbf{Split} & " + " & ".join([r"Clusters & Test"] * 3) + r" \\", r"\hline"]
per_ds = {ds: T[T.dataset == ds].reset_index(drop=True) for ds in C.DATASETS}
for i in range(len(per_ds["CD"])):
    cells = []
    for ds, d in per_ds.items():
        r = d.loc[i]
        cells += [r.held_out_clusters.replace(" ", ", "), f"{r.n_test} ({100 * r.n_test / r.n_molecules:.0f}\\%)"]
    lines.append(f"{i + 1} & " + " & ".join(cells) + r" \\")
lines += [r"\hline", r"\end{tabular}}", r"\end{table}"]
C.write(NAME, C.ESI, "\n".join(lines) + "\n", T)
