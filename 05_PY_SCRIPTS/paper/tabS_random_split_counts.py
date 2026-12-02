"""ESI table: train/test sizes of the random splits (tab:random_split_counts).

Sizes are identical for all 25 seeds, so there is one row per dataset/scheme.

    python 05_PY_SCRIPTS/paper/tabS_random_split_counts.py
Writes figures/esi/tabS_random_split_counts.tex and .csv
"""
import json
from pathlib import Path

import pandas as pd

import common as C

NAME = Path(__file__).stem

rows = []
for ds in C.DATASETS:
    man = json.loads((C.ROOT / f"01_DATASETS/{ds}/splits_manifest.json").read_text())
    r = [s for s in man["splits"] if s["type"] == "random"]
    assert len({s["n_test"] for s in r}) == 1
    rows.append({"task": "Regression", "dataset": ds, "label": C.DATASETS[ds], "n_train": r[0]["n_train"],
                 "n_test": r[0]["n_test"], "test_class_counts": "--"})
for sc in C.SCHEMES:
    man = json.loads((C.ROOT / f"08_CLASSIFICATION/01_DATASETS/{sc}/splits_manifest.json").read_text())
    r = man["splits"]
    assert len({tuple(s["test_class_counts"]) for s in r}) == 1
    rows.append({"task": "Classification", "dataset": sc, "label": f"IS, {sc}", "n_train": r[0]["n_train"],
                 "n_test": r[0]["n_test"], "test_class_counts": " / ".join(map(str, r[0]["test_class_counts"]))})
T = pd.DataFrame(rows)

lines = [r"\begin{table}[h]", r"\centering",
         r"\caption{Train and test set sizes for the 25 random splits (seeds 0--24). Sizes are the same for every "
         r"seed. Classification splits are stratified; test-set class counts are listed from the most to the "
         r"least sensitive class.}",
         rf"\label{{tab:{NAME}}}", r"\begin{tabular}{llrrl}", r"\hline",
         r"\textbf{Task} & \textbf{Dataset} & \textbf{Train} & \textbf{Test} & \textbf{Test class counts} \\",
         r"\hline"]
lines += [f"{r.task} & {r.label} & {r.n_train} & {r.n_test} & {r.test_class_counts} \\\\" for r in T.itertuples()]
lines += [r"\hline", r"\end{tabular}", r"\end{table}"]
C.write(NAME, C.ESI, "\n".join(lines) + "\n", T.drop(columns="label"))
