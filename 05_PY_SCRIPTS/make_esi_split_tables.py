"""ESI 'Data splits' section: silhouette sweep figure and split-count tables.

Run from the repo root, after cluster_quality.py has written
07_OUTPUTS/cluster_quality/cluster_quality_summary.csv:

    python 05_PY_SCRIPTS/cluster_quality.py --k-min 2 --k-max 20 --seeds 5
    python 05_PY_SCRIPTS/make_esi_split_tables.py

Writes figures/esi/silhouette_sweep.{pdf,png} and figures/esi/split_tables.tex.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "figures" / "esi"
OUT.mkdir(parents=True, exist_ok=True)
REG = ["CD", "HOF", "IS"]
NAMES = {"CD": r"$\rho_{cryst}$", "HOF": "HOF", "IS": "IS"}
TEX = {"CD": r"\(\rho_{cryst}\)", "HOF": "HOF", "IS": "IS"}
SCHEMES = ["binary", "tertiary", "quaternary", "quinary"]

# --- silhouette sweep figure ------------------------------------------------
summ = pd.read_csv(ROOT / "07_OUTPUTS/cluster_quality/cluster_quality_summary.csv")
fig, axes = plt.subplots(1, 3, figsize=(9, 2.8), sharey=True)
for ax, ds in zip(axes, REG):
    g = summ[summ["dataset"] == ds].sort_values("k")
    ax.fill_between(g["k"], g["silhouette"] - g["silhouette_sd"],
                    g["silhouette"] + g["silhouette_sd"], color="#0072B2", alpha=0.2, lw=0)
    ax.plot(g["k"], g["silhouette"], color="#0072B2", marker="o", ms=3, lw=1.5)
    ax.axvline(10, color="grey", ls="--", lw=0.8)
    ax.set_title(NAMES[ds])
    ax.set_xlabel(r"Number of clusters $k$")
    ax.set_xticks(range(2, 21, 2))
    ax.grid(alpha=0.3)
axes[0].set_ylabel("Silhouette score")
fig.tight_layout()
for ext in ("pdf", "png"):
    fig.savefig(OUT / f"silhouette_sweep.{ext}", dpi=300)

# --- tables -------------------------------------------------------------------
man = {ds: json.loads((ROOT / f"01_DATASETS/{ds}/splits_manifest.json").read_text()) for ds in REG}
cman = {s: json.loads((ROOT / f"08_CLASSIFICATION/01_DATASETS/{s}/splits_manifest.json").read_text())
        for s in SCHEMES}
lines = []

# random splits: sizes are identical for every seed
lines += [r"\begin{table}[h]", r"\centering",
          r"\caption{Train and test set sizes for the 25 random splits (seeds 0--24). Sizes are the same for every seed. "
          r"Classification splits are stratified; test-set class counts are listed from the most to the least sensitive class.}",
          r"\label{tab:random_split_counts}", r"\begin{tabular}{llrrl}", r"\hline",
          r"\textbf{Task} & \textbf{Dataset} & \textbf{Train} & \textbf{Test} & \textbf{Test class counts} \\", r"\hline"]
for ds in REG:
    r = [s for s in man[ds]["splits"] if s["type"] == "random"]
    assert len({s["n_test"] for s in r}) == 1
    lines.append(f"Regression & {TEX[ds]} & {r[0]['n_train']} & {r[0]['n_test']} & -- \\\\")
for sc in SCHEMES:
    r = cman[sc]["splits"]
    assert len({tuple(s["test_class_counts"]) for s in r}) == 1
    cc = " / ".join(str(c) for c in r[0]["test_class_counts"])
    lines.append(f"Classification & IS, {sc} & {r[0]['n_train']} & {r[0]['n_test']} & {cc} \\\\")
lines += [r"\hline", r"\end{tabular}", r"\end{table}", ""]

# cluster splits: one row per split, datasets side by side
lines += [r"\begin{table}[h]", r"\centering",
          r"\caption{Held-out clusters and test set size (\% of molecules) for each of the 25 cluster-based splits. "
          r"Cluster numbers refer to Table~\ref{tab:clustering_statistics} and are separate for each dataset.}",
          r"\label{tab:cluster_split_counts}", r"{\setlength{\tabcolsep}{4pt}",
          r"\begin{tabular}{c ll ll ll}", r"\hline",
          " & " + " & ".join(rf"\multicolumn{{2}}{{c}}{{{TEX[ds]} (\emph{{N}} = {man[ds]['n_molecules']})}}" for ds in REG) + r" \\",
          r"\textbf{Split} & " + " & ".join([r"Clusters & Test"] * 3) + r" \\", r"\hline"]
cl = {ds: [s for s in man[ds]["splits"] if s["type"] == "cluster"] for ds in REG}
for i in range(25):
    cells = []
    for ds in REG:
        s, n = cl[ds][i], man[ds]["n_molecules"]
        held = ", ".join(str(c) for c in sorted(s["held_out_clusters"]))
        cells += [held, f"{s['n_test']} ({100 * s['n_test'] / n:.0f}\\%)"]
    lines.append(f"{i + 1} & " + " & ".join(cells) + r" \\")
lines += [r"\hline", r"\end{tabular}}", r"\end{table}"]
(OUT / "split_tables.tex").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
