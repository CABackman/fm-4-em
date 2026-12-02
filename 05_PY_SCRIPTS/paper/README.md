# Paper tables and figures

One script per table or figure. Each script is named after what it makes and writes
files with the same name: `tab_regression_random.py` -> `figures/main/tab_regression_random.tex`
plus `.csv` (the numbers in the table). Figures write `.pdf`, `.png` and `.csv` (the plotted data).
The LaTeX label is `tab:<script name>`.

`common.py` is not a table: it holds the loading, statistics and formatting the scripts share.

The tables and figures about data and splits can be run at any time. The results ones need the grid. Run after the grid has finished (results are read from `07_OUTPUTS`; set `FM4EM_RESULTS`
to read another folder), from the repo root:

    for f in 05_PY_SCRIPTS/paper/t*.py 05_PY_SCRIPTS/paper/fig*.py; do python "$f"; done

If the grid is not complete, each script prints which runs are missing and marks its output:
`% INCOMPLETE` on the first line of a `.tex`, a `<name>.INCOMPLETE.txt` next to a figure, and a
dagger on any cell with fewer than 25 splits. The ESI `longtable`s need `\usepackage{longtable}`.

| Script | Paper item (original numbering) |
|---|---|
| `tab_class_counts.py` | Main: IS class definitions and counts (Table 1) |
| `tab_cluster_sizes.py` | Main: molecules per cluster (Table 3) |
| `fig_split_similarity.py` | Main: train-test Tanimoto similarity, random vs cluster (Figure 3) |
| `tab_regression_random.py` | Main: regression RMSE/R² per representation, random splits (Table 4) |
| `tab_regression_cluster.py` | Main: same for cluster splits, plus pooled RMSE/R² (Table 6) |
| `tab_ranks_random.py` | Main: average ranks, Friedman, Nemenyi, random splits (Table 5) |
| `tab_ranks_cluster.py` | Main: same for cluster splits (Table 7) |
| `tab_classification_balanced_accuracy.py` | Main: balanced accuracy per representation and scheme (Table 8) |
| `fig_parity.py` | Main: parity plots (Figure 2) |
| `fig_head_ranks.py` | Main: mean rank of each prediction head per representation (Figure 4) |
| `fig_confusion_matrices.py` | Main: confusion matrices (Figure 5) |
| `tabS_regression_random_all.py` | ESI: RMSE/MAE/R² for every representation and head, random (Tables S.1–S.3) |
| `tabS_regression_cluster_all.py` | ESI: same for cluster splits, plus pooled (Tables S.5–S.7) |
| `tabS_ttest_random.py` | ESI: corrected resampled t-tests vs best, random (Table S.4) |
| `tabS_ttest_cluster.py` | ESI: same for cluster splits (Table S.8) |
| `tabS_classification_balanced_accuracy_all.py` | ESI: balanced accuracy per representation and head (Table S.9) |
| `tabS_classification_ttest.py` | ESI: t-tests vs best for classification (Table S.10) |
| `tabS_classification_f1.py` | ESI: macro F1 per representation and head (new; the "Table ??" in Section 2.6) |
| `tabS_classification_ranks.py` | ESI: average ranks by balanced accuracy (new) |
| `figS_target_distributions.py` | ESI: target distributions (Figure S.1) |
| `figS_IS_by_source.py` | ESI: IS values by source (Figure S.2) |
| `figS_silhouette_sweep.py` | ESI: silhouette score vs k (needs `cluster_quality.py` output first) |
| `tabS_random_split_counts.py` | ESI: random split sizes |
| `tabS_cluster_split_counts.py` | ESI: held-out clusters and test size per cluster split |
| `figS_residuals.py` | ESI: residual plots (Figure S.3) |
| `figS_cluster_projection.py` | ESI: PCA of the cluster-split features, coloured by cluster and target (new, R4.1) |

## How the numbers are computed

- **Mean (SD)**: over the 25 splits of one type. Main-text tables first average the metric over
  the prediction heads within each split, so each split gives one number per representation.
- **Pooled** (cluster splits only): RMSE and R² over the test predictions of all 25 splits
  together, per head, then averaged over heads in the main table.
- **Ranks**: within each dataset x head x split, representations are ranked 1–7 by RMSE (or by
  balanced accuracy, highest = 1). Only settings in which all seven representations finished are
  ranked, so every setting contributes ranks 1..7. Figure 4 ranks the four heads within each
  dataset x representation x split instead, so each row sums to 10.
- **Friedman / Nemenyi**: Friedman test over the ranked settings; Nemenyi critical difference
  at alpha = 0.05 (Demšar 2006).
- **Comparison with the best**: per dataset (or scheme), the representation with the best mean
  is compared with each other one, paired by split, with the Nadeau–Bengio corrected resampled
  t-test (one-sided, variance inflated by n_test/n_train) and Holm adjustment over the six
  comparisons. These give the underlining in the main tables.
