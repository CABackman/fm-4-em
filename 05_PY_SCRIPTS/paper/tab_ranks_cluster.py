"""Main-text table: average rank of each representation, cluster splits (was Table 7).

Within every dataset x prediction head x split, the seven representations are ranked by
test RMSE (1 = lowest; ties share the average rank). Only settings in which all seven
representations finished are ranked, so each setting contributes ranks 1..7. Ranks are
then averaged over heads and splits per dataset, and over everything for 'All'.
Friedman test across representations and the Nemenyi critical difference (alpha = 0.05)
are given per column.

    python 05_PY_SCRIPTS/paper/tab_ranks_cluster.py
Writes figures/main/tab_ranks_cluster.tex and .csv
"""
from pathlib import Path

import common as C

NAME = Path(__file__).stem
SPLIT = "cluster"
BLOCK = ["dataset", "model", "split"]

df = C.load_regression()
df = df[df["split_type"] == SPLIT]
note = C.coverage(df, C.DATASETS, C.REG_HEADS, f"regression, {SPLIT} splits")

ranked = C.per_split_ranks(df, BLOCK, "embedding", len(C.REPS), "RMSE", lower_is_better=True)
caption = (r"Average rank of each representation by test RMSE on the 25 cluster splits (rank 1 = lowest RMSE). "
           r"Representations are ranked within each dataset, prediction head and split, and the ranks are "
           r"averaged over heads and splits. Bold: best average rank. Friedman \(p\): test that all representations "
           r"rank equally. Nemenyi CD: critical difference in average rank (\(\alpha = 0.05\)). "
           r"Settings: number of dataset/head/split combinations ranked.")
tex, csv = C.rank_table(ranked, C.DATASETS, "dataset", BLOCK, "RMSE", caption, NAME)
C.write(NAME, C.MAIN, tex, csv, note)
