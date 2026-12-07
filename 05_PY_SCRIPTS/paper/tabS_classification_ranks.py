"""ESI table: average rank of each representation by balanced accuracy, classification.

Same procedure as tab_ranks_random: within every scheme x classification head x split the
seven representations are ranked by balanced accuracy (1 = highest), only settings where
all seven finished are ranked, and ranks are averaged per scheme and overall. Friedman p
and the Nemenyi critical difference are given per column.

    python 05_PY_SCRIPTS/paper/tabS_classification_ranks.py
Writes figures/esi/tabS_classification_ranks.tex and .csv
"""
from pathlib import Path

import common as C

NAME = Path(__file__).stem
BLOCK = ["dataset", "model", "split"]

df = C.load_classification()
note = C.coverage(df, C.SCHEMES, C.CLS_HEADS, "classification")

ranked = C.per_split_ranks(df, BLOCK, "embedding", len(C.REPS), "balanced_accuracy", lower_is_better=False)
caption = (r"Average rank of each representation by balanced accuracy over the 25 stratified random splits "
           r"(rank 1 = highest). Representations are ranked within each scheme, classification head and split, "
           r"and the ranks are averaged over heads and splits. Bold: best average rank. Friedman \(p\): test that "
           r"all representations rank equally. Nemenyi CD: critical difference in average rank "
           r"(\(\alpha = 0.05\)). Settings: number of scheme/head/split combinations ranked.")
tex, csv = C.rank_table(ranked, C.SCHEMES, "dataset", BLOCK, "balanced_accuracy", caption, NAME)
C.write(NAME, C.ESI, tex, csv.rename(columns={"group": "scheme"}), note)
