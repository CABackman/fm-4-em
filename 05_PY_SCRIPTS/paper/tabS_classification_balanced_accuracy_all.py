"""ESI table: balanced accuracy for every representation and classification head (was Table S.9).

Mean (SD) over the 25 stratified random splits. Bold = best representation for that head
and scheme.

    python 05_PY_SCRIPTS/paper/tabS_classification_balanced_accuracy_all.py
Writes figures/esi/tabS_classification_balanced_accuracy_all.tex and .csv
"""
from pathlib import Path

import common as C

NAME = Path(__file__).stem
METRIC = "balanced_accuracy"

df = C.load_classification()
note = C.coverage(df, C.SCHEMES, C.CLS_HEADS, "classification")

summ = (df.groupby(["dataset", "model", "embedding"])[METRIC]
          .agg(mean="mean", sd="std", n_splits="size").reset_index()
          .rename(columns={"dataset": "scheme"}))

rows = []
for emb, name in C.REPS.items():
    for i, (head, hname) in enumerate(C.CLS_HEADS.items()):
        cells = []
        for s in C.SCHEMES:
            d = summ[(summ.scheme == s) & (summ.model == head)].set_index("embedding")
            if emb not in d.index:
                cells.append("--")
                continue
            r = d.loc[emb]
            cells.append(C.mark(C.msd(r["mean"], r["sd"], 3), emb == C.best(d["mean"], False),
                                partial=r.n_splits < C.N_SPLITS))
        rows.append(f"{name if i == 0 else ''} & {hname} & " + " & ".join(cells) + r" \\")
    rows.append(r"\hline")

caption = (r"Held-out balanced accuracy, mean (SD) over the 25 stratified random splits, for every representation "
           r"and classification head. Bold: best representation for that head and scheme."
           + (C.PARTIAL_NOTE if (summ.n_splits < C.N_SPLITS).any() else ""))
header = (r"\textbf{Representation} & \textbf{Head} & "
          + " & ".join(rf"\textbf{{{n}}}" for n in C.SCHEMES.values()))
C.write(NAME, C.ESI, C.longtable("llcccc", header, rows, caption, NAME), summ, note)
