"""Shared helpers for the paper table/figure scripts in this folder.

Each script in this folder makes exactly one table or figure, named after the
script (tab_regression_random.py -> figures/main/tab_regression_random.tex/.csv).
This module only loads the grid results and holds the formatting and statistics
that several scripts share.

Results are read from 07_OUTPUTS (set FM4EM_RESULTS to read another folder).
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
RESULTS = Path(os.environ.get("FM4EM_RESULTS", ROOT / "07_OUTPUTS"))
MAIN = ROOT / "figures" / "main"
ESI = ROOT / "figures" / "esi"

N_SPLITS = 25  # per split type, as in run_all.py

# Representations in table order, with the names used in the paper.
REPS = {
    "morgan_fps": "ECFP4",
    "hq_descriptor": "QU",
    "rdkit_descriptors": "RDKit 2D",
    "chemeleon": "CheMeleon",
    "molclr": "MolCLR",
    "maceoff_large": "MACE-OFF",
    "maceoff_large_randinit": "MACE-OFF (rand.)",
}
REG_HEADS = {"linear": "LR", "rf": "RF", "xgboost": "XGB", "mlp": "MLP"}
CLS_HEADS = {"svc": "SVC", "logreg": "Logistic regression", "rf": "Random forest",
             "lightgbm": "LightGBM", "bayes": "Naive Bayes", "xgboost": "XGBoost"}
DATASETS = {"CD": r"\(\rho_{cryst}\)", "HOF": "HOF", "IS": "IS"}
DATASET_LABELS = {"CD": r"$\rho_{cryst}$ (g cm$^{-3}$)", "HOF": r"HOF (kJ mol$^{-1}$)",
                  "IS": r"IS (ln J)"}
SCHEMES = {"binary": "Binary", "tertiary": "Ternary", "quaternary": "Quaternary",
           "quinary": "Quinary"}
DIGITS = {"CD": 3, "HOF": 1, "IS": 3}  # decimals for RMSE/MAE; R2 and BAcc use 3


# --- loading ------------------------------------------------------------------

def _runs(pattern: str, keep_predictions: bool) -> tuple[pd.DataFrame, list[dict]]:
    rows, preds = [], []
    for p in sorted(RESULTS.glob(pattern)):
        s = json.loads(p.read_text())
        split = s["split"]
        row = {"dataset": s.get("dataset") or s.get("classification"),
               "embedding": s["embedding"], "model": s["model"], "split": split,
               "split_type": "cluster" if split.startswith("cluster") else "random",
               "n_train": s["n_train"], "n_test": s["n_test"]}
        row.update({k: v for k, v in s["test_metrics"].items() if isinstance(v, (int, float))})
        if "confusion_matrix" in s["test_metrics"]:
            row["confusion_matrix"] = s["test_metrics"]["confusion_matrix"]
        rows.append(row)
        if keep_predictions:
            preds.append({**row, **s["test_predictions"]})
    df = pd.DataFrame(rows)
    return df[df["embedding"].isin(REPS)] if len(df) else df, preds


def load_regression(predictions: bool = False):
    """One row per finished regression run (RMSE, MAE, R2, n_train, n_test).

    With predictions=True also returns a long DataFrame of test predictions."""
    df, preds = _runs("regression/*/*/*/*/seed=*/summary.json", predictions)
    if not predictions:
        return df
    P = pd.concat([pd.DataFrame({k: p[k] for k in ("dataset", "embedding", "model", "split",
                                                   "split_type", "mol_id", "y_true", "y_pred")})
                   for p in preds], ignore_index=True)
    return df, P


def load_classification() -> pd.DataFrame:
    df, _ = _runs("classification/*/*/*/random_seed*/summary.json", False)
    return df


def test_sizes(split_type: str) -> str:
    """Test-set size per dataset from the split manifests, e.g. '92, 41 and 164' for the
    random splits or '71--110, ...' (range over splits) for the cluster splits."""
    out = []
    for ds in DATASETS:
        man = json.loads((ROOT / f"01_DATASETS/{ds}/splits_manifest.json").read_text())
        n = [s["n_test"] for s in man["splits"] if s["type"] == split_type]
        out.append(str(min(n)) if min(n) == max(n) else f"{min(n)}--{max(n)}")
    return f"{out[0]}, {out[1]} and {out[2]}"


# --- coverage -----------------------------------------------------------------

def coverage(df: pd.DataFrame, groups: dict, heads: dict, what: str) -> str:
    """Compare finished runs with the full grid and print what is missing.

    Returns a LaTeX comment line for the top of the .tex file ('' if complete)."""
    expected = len(groups) * len(REPS) * len(heads) * N_SPLITS
    have = len(df)
    if have == 0:
        raise SystemExit(f"{what}: no finished runs yet, nothing written")
    if have == expected:
        print(f"{what}: complete ({have} runs)")
        return ""
    print(f"WARNING {what}: {have}/{expected} runs finished. Runs per group:")
    if have:
        n = df.groupby(["dataset", "embedding"]).size().unstack(fill_value=0)
        print(n.reindex(index=list(groups), columns=list(REPS), fill_value=0).to_string())
    return f"% INCOMPLETE: {have}/{expected} runs ({what}); regenerate when the grid has finished.\n"


def complete_blocks(df: pd.DataFrame, block: list[str], over: str, n: int) -> pd.DataFrame:
    """Keep only blocks (e.g. dataset x head x split) in which all n items of `over` exist,
    so that ranks and paired tests always compare the same set of runs."""
    size = df.groupby(block)[over].transform("nunique")
    return df[size == n]


# --- aggregation and statistics ---------------------------------------------------

def head_averaged(df: pd.DataFrame, metrics: list[str], heads: dict) -> pd.DataFrame:
    """Average each metric over prediction heads within each split (only splits where
    all heads finished), giving one value per dataset x representation x split."""
    df = complete_blocks(df, ["dataset", "embedding", "split"], "model", len(heads))
    return (df.groupby(["dataset", "embedding", "split"], as_index=False)
              .agg({**{m: "mean" for m in metrics}, "n_train": "first", "n_test": "first"}))


def corrected_ttest(diff: np.ndarray, n_train: np.ndarray, n_test: np.ndarray) -> tuple[float, float]:
    """Nadeau-Bengio corrected resampled t-test on per-split differences.

    One-sided: H1 is mean(diff) > 0, i.e. the compared representation is worse than the
    best. The variance is inflated by n_test/n_train (mean over splits) to account for
    overlapping training sets."""
    J = len(diff)
    ratio = float(np.mean(np.asarray(n_test) / np.asarray(n_train)))
    var = np.var(diff, ddof=1)
    if var == 0:
        return np.nan, np.nan
    t = np.mean(diff) / np.sqrt((1 / J + ratio) * var)
    return float(t), float(stats.t.sf(t, J - 1))


def holm(p: pd.Series) -> pd.Series:
    """Holm step-down adjusted p-values."""
    p = p.astype(float)
    order = p.sort_values().index
    m = len(p)
    adj = (p[order] * np.arange(m, 0, -1)).cummax().clip(upper=1.0)
    return adj.reindex(p.index)


def compare_to_best(df: pd.DataFrame, metric: str, lower_is_better: bool, by: str = "dataset") -> pd.DataFrame:
    """For each `by` group: find the representation with the best mean metric and test every
    other representation against it, paired by split (corrected resampled t-test, Holm
    within the group). `df` has one row per by x embedding x split."""
    out = []
    for g, d in df.groupby(by):
        d = complete_blocks(d, ["split"], "embedding", d["embedding"].nunique())
        wide = d.pivot(index="split", columns="embedding", values=metric)
        means = wide.mean()
        best = means.idxmin() if lower_is_better else means.idxmax()
        sizes = d.drop_duplicates("split").set_index("split").loc[wide.index]
        rows = []
        for emb in [e for e in REPS if e in wide.columns and e != best]:
            diff = wide[emb] - wide[best] if lower_is_better else wide[best] - wide[emb]
            t, p = corrected_ttest(diff.values, sizes["n_train"].values, sizes["n_test"].values)
            rows.append({by: g, "best": best, "compared": emb, "n_splits": len(wide),
                         "best_mean": means[best], "other_mean": means[emb],
                         "diff": float(diff.mean()), "t": t, "p": p})
        r = pd.DataFrame(rows)
        r["p_holm"] = holm(r["p"])
        r["worse"] = r["p_holm"] < 0.05
        out.append(r)
    return pd.concat(out, ignore_index=True)


def per_split_ranks(df: pd.DataFrame, block: list[str], item: str, n: int, metric: str,
                    lower_is_better: bool) -> pd.DataFrame:
    """Rank `item` within each block (rank 1 = best, ties get the average rank).
    Only blocks with all n items are ranked, so every block contributes ranks 1..n."""
    df = complete_blocks(df, block, item, n).copy()
    df["rank"] = df.groupby(block)[metric].rank(ascending=lower_is_better, method="average")
    return df


# Studentised range / sqrt(2) at alpha = 0.05 (Demsar 2006, Table 5a), by number of items k.
NEMENYI_Q05 = {2: 1.960, 3: 2.343, 4: 2.569, 5: 2.728, 6: 2.850, 7: 2.949, 8: 3.031,
               9: 3.102, 10: 3.164}


def friedman_nemenyi(ranked: pd.DataFrame, block: list[str], item: str, metric: str) -> dict:
    """Friedman test over all complete blocks and the Nemenyi critical difference."""
    wide = ranked.pivot_table(index=block, columns=item, values=metric)
    k, N = wide.shape[1], wide.shape[0]
    chi2, p = stats.friedmanchisquare(*[wide[c].values for c in wide.columns])
    cd = NEMENYI_Q05[k] * np.sqrt(k * (k + 1) / (6 * N))
    return {"k": k, "n_blocks": N, "chi2": chi2, "p": p, "nemenyi_cd": cd}


def best(values: pd.Series, lower_is_better: bool):
    """Index of the best value, or None if there are no values yet."""
    v = values.dropna()
    if v.empty:
        return None
    return v.idxmin() if lower_is_better else v.idxmax()


def rank_table(ranked: pd.DataFrame, groups: dict, group_col: str, block: list[str],
               metric: str, caption: str, label: str) -> tuple[str, pd.DataFrame]:
    """Average-rank table: one column per group (dataset or scheme) plus 'All', one row per
    representation, and Friedman p, Nemenyi critical difference and number of settings
    (blocks) per column. `ranked` comes from per_split_ranks()."""
    cols = {g: n for g, n in groups.items() if g in set(ranked[group_col])}
    table, tests = {}, {}
    for g in list(cols) + ["All"]:
        d = ranked if g == "All" else ranked[ranked[group_col] == g]
        table[g] = d.groupby("embedding")["rank"].mean()
        tests[g] = friedman_nemenyi(d, block, "embedding", metric) if len(d) else {}
    T = pd.DataFrame(table).reindex(list(REPS))
    lines = [r"\begin{table}[h]", r"\centering", rf"\caption{{{caption}}}", rf"\label{{tab:{label}}}",
             r"\begin{tabular}{l" + "c" * (len(cols) + 1) + "}", r"\hline",
             r"\textbf{Representation} & " + " & ".join(rf"\textbf{{{n}}}" for n in cols.values())
             + r" & \textbf{All} \\", r"\hline"]
    for emb, name in REPS.items():
        cells = [mark("--" if pd.isna(T.loc[emb, g]) else f"{T.loc[emb, g]:.2f}",
                      emb == best(T[g], True)) for g in T.columns]
        lines.append(f"{name} & " + " & ".join(cells) + r" \\")
    lines.append(r"\hline")
    for key, name, f in [("p", r"Friedman \(p\)", fmt_p), ("nemenyi_cd", "Nemenyi CD", lambda v: f"{v:.2f}"),
                         ("n_blocks", "Settings", lambda v: f"{v:d}")]:
        lines.append(name + " & " + " & ".join(f(tests[g][key]) if tests[g] else "--" for g in T.columns)
                     + r" \\")
    lines += [r"\hline", r"\end{tabular}", r"\end{table}"]
    csv = T.rename_axis("embedding").reset_index()
    stats_rows = pd.DataFrame(tests).T.rename_axis("group").reset_index()
    return "\n".join(lines) + "\n", pd.concat([csv, stats_rows], ignore_index=True)


def longtable(colspec: str, header: str, rows: list[str], caption: str, label: str) -> str:
    """A longtable (needs \\usepackage{longtable}) for the long ESI tables."""
    return "\n".join([rf"\begin{{longtable}}{{{colspec}}}", rf"\caption{{{caption}}}\label{{tab:{label}}} \\",
                      r"\hline", header + r" \\", r"\hline", r"\endhead", *rows,
                      r"\end{longtable}"]) + "\n"


def ttest_rows(tests: pd.DataFrame, group_names: dict, digits) -> list[str]:
    """Rows for the ESI comparison-with-best tables (output of compare_to_best)."""
    rows = []
    for g, name in group_names.items():
        d = tests[tests.iloc[:, 0] == g]
        for i, (_, r) in enumerate(d.iterrows()):
            dg = digits[g] if isinstance(digits, dict) else digits
            first = f"{name} & {REPS[r.best]}" if i == 0 else " & "
            rows.append(f"{first} & {REPS[r.compared]} & {r.n_splits} & {r.best_mean:.{dg}f} & "
                        f"{r.other_mean:.{dg}f} & {r['diff']:.{dg}f} & {r.t:.2f} & {fmt_p(r.p)} & "
                        f"{fmt_p(r.p_holm)} & {'Yes' if r.worse else 'No'} \\\\")
        if len(d):
            rows.append(r"\hline")
    return rows


# --- formatting -----------------------------------------------------------------

def msd(mean: float, sd: float, digits: int) -> str:
    """'mean (SD)' as in the original tables."""
    if pd.isna(mean):
        return "--"
    return f"{mean:.{digits}f} ({sd:.{digits}f})"


def mark(text: str, bold: bool = False, underline: bool = False, partial: bool = False) -> str:
    if bold:
        text = rf"\textbf{{{text}}}"
    if underline:
        text = rf"\underline{{{text}}}"
    if partial:
        text += r"\textsuperscript{\dag}"
    return text


PARTIAL_NOTE = r" \textsuperscript{\dag}Fewer than 25 splits finished."


def fmt_p(p: float) -> str:
    return "--" if pd.isna(p) else ("<0.001" if p < 0.001 else f"{p:.3f}")


def write(name: str, where: Path, tex: str, csv: pd.DataFrame, note: str = "") -> None:
    """Write <where>/<name>.tex and <where>/<name>.csv."""
    where.mkdir(parents=True, exist_ok=True)
    (where / f"{name}.tex").write_text(note + tex)
    csv.to_csv(where / f"{name}.csv", index=False)
    print(f"wrote {where / name}.tex and .csv")


def save_fig(fig, name: str, where: Path, csv: pd.DataFrame, note: str = "") -> None:
    """Write <where>/<name>.pdf/.png and the plotted data as <where>/<name>.csv."""
    where.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(where / f"{name}.{ext}", dpi=300, bbox_inches="tight")
    csv.to_csv(where / f"{name}.csv", index=False)
    if note:
        (where / f"{name}.INCOMPLETE.txt").write_text(note.lstrip("% "))
    elif (where / f"{name}.INCOMPLETE.txt").exists():
        (where / f"{name}.INCOMPLETE.txt").unlink()
    print(f"wrote {where / name}.pdf/.png and .csv")
