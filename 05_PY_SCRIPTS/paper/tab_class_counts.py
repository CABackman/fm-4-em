"""Main-text table: class definitions and molecule counts for IS classification (was Table 1,
tab:class_label_summary).

Counts come from the class columns of 08_CLASSIFICATION/01_DATASETS/combined_IS_dataset.csv
(class 0 = most sensitive). Boundaries are those of Quayle et al.

    python 05_PY_SCRIPTS/paper/tab_class_counts.py
Writes figures/main/tab_class_counts.tex and .csv
"""
from pathlib import Path

import pandas as pd

import common as C

NAME = Path(__file__).stem
BOUNDS = {"binary": [8], "tertiary": [6, 20], "quaternary": [4, 10, 30], "quinary": [3, 8, 18, 40]}  # J


def ranges(b):
    r = [rf"\(\mathrm{{IS}} \leq {b[0]}\)"]
    r += [rf"\({lo} < \mathrm{{IS}} \leq {hi}\)" for lo, hi in zip(b, b[1:])]
    return r + [rf"\(\mathrm{{IS}} > {b[-1]}\)"]


data = pd.read_csv(C.ROOT / "08_CLASSIFICATION/01_DATASETS/combined_IS_dataset.csv")
rows = [{"scheme": sc, "class": c, "range": rng, "count": int((data[sc] == c).sum())}
        for sc, b in BOUNDS.items() for c, rng in enumerate(ranges(b))]
T = pd.DataFrame(rows)

lines = [r"\begin{table}[ht]", r"\centering",
         rf"\caption{{Class definitions and sample counts for impact sensitivity (IS) classification (\emph{{N}} = {len(data)}).}}",
         rf"\label{{tab:{NAME}}}", r"\begin{tabular}{c l r}", r"\hline",
         r"\textbf{Classes} & \textbf{IS range (J)} & \textbf{Sample count} \\", r"\hline"]
for sc, d in T.groupby("scheme", sort=False):
    for i, r in enumerate(d.itertuples()):
        first = rf"\multirow{{{len(d)}}}{{*}}{{{C.SCHEMES[sc]}}}" if i == 0 else ""
        lines.append(f"{first} & {r.range} & {r.count} \\\\")
    lines.append(r"\hline")
lines += [r"\end{tabular}", r"\end{table}"]
C.write(NAME, C.MAIN, "\n".join(lines) + "\n", T)
