"""Build the CD, HOF and IS datasets from the raw source files.

Replaces the ad-hoc cells in 06_NOTEBOOKS/01_preprocess+splits.ipynb and
08_CLASSIFICATION/01_IS_classification_preprocessing.ipynb. Every row that is
removed or merged is recorded with a step name and a reason, so the cleaning
counts in the paper can be generated from the log instead of by hand.

Raw sources (01_DATASETS/):
- APP2024_original.csv   Appleton et al. 2024 compilation. Rows with
                         prop == "log(h50) exp" are the Mathieu impact
                         sensitivity set (log10 of h50 in cm, 2.5 kg weight);
                         "HOF exp" rows are the heat-of-formation set; every
                         row carries a crystal density.
- MANNER_IS.csv          MARRS impact sensitivity (logImpact_J is log10 J;
                         `threshold` marks censored values).
- QU_IS.csv              Quayle impact sensitivity (J; censored values are
                         strings such as ">40").

Molecules are identified by RDKit canonical isomeric SMILES (`mol_id`).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from scipy.constants import g as STANDARD_GRAVITY

RDLogger.DisableLog("rdApp.*")

DROP_WEIGHT_KG = 2.5  # ERL type 12 drop-weight mass used for the Mathieu h50 values

# Class boundaries (J) used for the IS classification tasks. Bins are
# right-inclusive, as with pd.cut in the original notebook; binary is IS > 8 J.
CLASS_CUTOFFS: dict[str, list[float]] = {
    "binary": [8.0],
    "tertiary": [6.0, 20.0],
    "quaternary": [4.0, 10.0, 30.0],
    "quinary": [3.0, 8.0, 18.0, 40.0],
}


@dataclass
class CleaningConfig:
    """Choices that change which molecules/values end up in the datasets."""

    # How to combine several uncensored measurements of one molecule:
    # "median_log" (median of log10 J) or "first" (legacy: keep first by source priority).
    aggregate: str = "median_log"
    # Source priority, only used when aggregate == "first".
    source_priority: tuple[str, ...] = ("QUAYLE", "MATHIEU", "MARRS")
    # Keep a censored-only molecule in the classification set when its bound
    # puts it in the same class under every scheme in CLASS_CUTOFFS.
    keep_unambiguous_censored_for_classification: bool = True
    # Rows to remove, matched on source + SMILES, each with a reason.
    manual_exclusions_csv: Path | None = None


@dataclass
class CleaningLog:
    """Per-record log of every row removed or merged."""

    records: list[dict] = field(default_factory=list)
    counts: list[dict] = field(default_factory=list)

    def drop(self, df: pd.DataFrame, dataset: str, step: str, reason: str | pd.Series) -> None:
        if df.empty:
            return
        out = pd.DataFrame(
            {
                "dataset": dataset,
                "source": df["source"].values,
                "source_row": df["source_row"].values,
                "smiles": df["smiles_raw"].values,
                "mol_id": df["mol_id"].values if "mol_id" in df else None,
                "step": step,
                "reason": reason if isinstance(reason, str) else np.asarray(reason),
            }
        )
        self.records.extend(out.to_dict("records"))

    def count(self, dataset: str, step: str, df: pd.DataFrame, unit: str = "rows") -> None:
        by_src = df["source"].value_counts().to_dict() if len(df) else {}
        self.counts.append({"dataset": dataset, "step": step, "unit": unit,
                            "total": len(df), **{f"n_{k}": v for k, v in by_src.items()}})

    def records_frame(self) -> pd.DataFrame:
        return pd.DataFrame(self.records)

    def counts_frame(self) -> pd.DataFrame:
        return pd.DataFrame(self.counts).fillna(0)


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def canonical_smiles(smiles: str) -> str | None:
    mol = Chem.MolFromSmiles(str(smiles).strip())
    return Chem.MolToSmiles(mol) if mol is not None else None


def _standardise(df: pd.DataFrame, dataset: str, log: CleaningLog) -> pd.DataFrame:
    """Parse SMILES, drop unparseable and multi-component (salt/co-crystal) rows."""
    df = df.copy()
    df["mol_id"] = df["smiles_raw"].map(canonical_smiles)
    bad = df["mol_id"].isna()
    log.drop(df[bad], dataset, "unparseable_smiles", "RDKit could not parse SMILES")
    df = df[~bad]
    salt = df["mol_id"].str.contains(".", regex=False)
    log.drop(df[salt], dataset, "salt_or_cocrystal", "multi-component SMILES ('.')")
    df = df[~salt]
    log.count(dataset, "after_standardise", df)
    return df


def _apply_manual_exclusions(df: pd.DataFrame, dataset: str, log: CleaningLog,
                             cfg: CleaningConfig) -> pd.DataFrame:
    if cfg.manual_exclusions_csv is None or not Path(cfg.manual_exclusions_csv).exists():
        return df
    ex = pd.read_csv(cfg.manual_exclusions_csv, comment="#")
    if ex.empty:
        return df
    ex = ex[ex["dataset"].isin([dataset, "*"])].copy()
    ex["mol_id"] = ex["smiles"].map(canonical_smiles)
    hit = df.merge(ex[["source", "mol_id", "reason"]], on=["source", "mol_id"], how="left")["reason"]
    mask = hit.notna().values
    log.drop(df[mask], dataset, "manual_exclusion", hit[mask].values)
    df = df[~mask]
    log.count(dataset, "after_manual_exclusions", df)
    return df


# --------------------------------------------------------------------------- #
# raw loaders -> one row per measurement
# --------------------------------------------------------------------------- #
def load_appleton(raw_dir: Path) -> pd.DataFrame:
    app = pd.read_csv(raw_dir / "APP2024_original.csv")
    app = app.reset_index(names="source_row")
    app["smiles_raw"] = app["SMILES"]
    return app


def load_is_measurements(raw_dir: Path) -> pd.DataFrame:
    """All IS measurements in J, with censoring flag ('=', '>', '<')."""
    frames = []

    # Mathieu (via Appleton): log10(h50 / cm) -> E = m g h
    app = load_appleton(raw_dir)
    m = app[app["prop"] == "log(h50) exp"].copy()
    h50_m = np.power(10.0, m["val"].astype(float)) / 100.0
    m["value_J"] = DROP_WEIGHT_KG * STANDARD_GRAVITY * h50_m
    m["censor"] = "="
    m["source"] = "MATHIEU"
    frames.append(m[["source", "source_row", "smiles_raw", "value_J", "censor"]])

    # MARRS: log10 J, threshold column marks bounds
    mr = pd.read_csv(raw_dir / "MANNER_IS.csv", encoding="utf-8-sig")
    mr = mr.reset_index(names="source_row")
    mr["smiles_raw"] = mr["SMILES_dat"]
    mr["value_J"] = np.power(10.0, mr["logImpact_J"].astype(float))
    mr["censor"] = mr["threshold"].map({"greater than": ">", "less than": "<"}).fillna("=")
    mr["source"] = "MARRS"
    frames.append(mr[["source", "source_row", "smiles_raw", "value_J", "censor"]])

    # Quayle: J, censored values given as strings like ">40" or "<1"
    qu = pd.read_csv(raw_dir / "QU_IS.csv", encoding="utf-8-sig")
    qu = qu.reset_index(names="source_row")
    qu = qu[qu["SMILES"].notna()].copy()
    qu["smiles_raw"] = qu["SMILES"].astype(str).str.strip()
    raw_val = qu["Exp IS (J)"].astype(str).str.strip()
    parsed = raw_val.str.extract(r"^([<>]?)=?\s*([0-9.]+)$")
    qu["censor"] = parsed[0].replace("", "=")
    qu["value_J"] = pd.to_numeric(parsed[1], errors="coerce")
    qu["source"] = "QUAYLE"
    frames.append(qu[["source", "source_row", "smiles_raw", "value_J", "censor"]])

    return pd.concat(frames, ignore_index=True)


# --------------------------------------------------------------------------- #
# dataset builders
# --------------------------------------------------------------------------- #
def build_cd(raw_dir: Path, log: CleaningLog, cfg: CleaningConfig) -> pd.DataFrame:
    """Crystal density: every Appleton row carries one; one row per molecule."""
    ds = "CD"
    app = load_appleton(raw_dir)
    app["source"] = "APPLETON"
    log.count(ds, "raw", app)
    df = _standardise(app, ds, log)
    df = _apply_manual_exclusions(df, ds, log, cfg)
    df = df[df["Density [g/cc]"].notna()]
    # Appleton rows come from two tables with their own densities: the Mathieu
    # set (props log(h50) exp / HGAS calc / HSUB calc share one density) and the
    # HOF exp set. 54 molecules have different densities in the two (median
    # difference ~0.06 g/cc). Prefer the Mathieu-set density, as the original
    # keep-first rule did in practice, and log every conflict.
    df = df.assign(_hof=(df["prop"] == "HOF exp").astype(int)).sort_values(
        ["_hof", "source_row"], kind="stable")
    keep = ~df.duplicated("mol_id", keep="first")
    kept_val = df[keep].set_index("mol_id")["Density [g/cc]"]
    extra = df[~keep]
    differs = ~np.isclose(extra["Density [g/cc]"].values,
                          kept_val.reindex(extra["mol_id"]).values)
    log.drop(extra[differs], ds, "conflicting_density",
             [f"density {v} differs from kept Mathieu-set value {kept_val[m]}"
              for v, m in zip(extra["Density [g/cc]"][differs], extra["mol_id"][differs])])
    log.drop(extra[~differs], ds, "repeated_row",
             "same molecule listed under several Appleton properties")
    df = df[keep].sort_values("source_row")
    log.count(ds, "final", df, unit="molecules")
    return pd.DataFrame({"mol_id": df["mol_id"].values, "SMILES": df["SMILES"].values,
                         "OB": df["OB"].values, "val": df["Density [g/cc]"].values})


def build_hof(raw_dir: Path, log: CleaningLog, cfg: CleaningConfig) -> pd.DataFrame:
    """Solid-state heat of formation (kJ/mol), Appleton 'HOF exp' rows."""
    ds = "HOF"
    app = load_appleton(raw_dir)
    app = app[app["prop"] == "HOF exp"].copy()
    app["source"] = "APPLETON"
    log.count(ds, "raw", app)
    df = _standardise(app, ds, log)
    df = _apply_manual_exclusions(df, ds, log, cfg)
    dup = df.duplicated("mol_id", keep="first")
    if dup.any():
        log.drop(df[dup], ds, "repeated_row", "duplicate molecule")
        df = df[~dup]
    log.count(ds, "final", df, unit="molecules")
    return pd.DataFrame({"mol_id": df["mol_id"].values, "SMILES": df["SMILES"].values,
                         "OB": df["OB"].values, "val": df["val"].astype(float).values})


def _class_of(value: float, cutoffs: list[float]) -> int:
    """Right-inclusive bin index, matching pd.cut(..., bins=[-inf, *cutoffs, inf])."""
    return int(np.searchsorted(cutoffs, value, side="left"))


def _censored_class_is_fixed(censor: str, bound: float) -> bool:
    """True if '>bound' / '<bound' puts the molecule in one class under every scheme."""
    for cuts in CLASS_CUTOFFS.values():
        if censor == ">" and bound < cuts[-1]:
            return False
        if censor == "<" and bound > cuts[0]:
            return False
    return True


def build_is(raw_dir: Path, log: CleaningLog, cfg: CleaningConfig
             ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Impact sensitivity. Returns (regression set, classification set).

    The classification set is the regression set plus, optionally, censored-only
    molecules whose class is fixed by their bound. Both share values and IDs.
    """
    ds = "IS"
    meas = load_is_measurements(raw_dir)
    log.count(ds, "raw", meas)

    bad_val = meas["value_J"].isna()
    log.drop(meas[bad_val].assign(mol_id=None), ds, "non_numeric_value", "IS value could not be parsed")
    meas = meas[~bad_val]

    meas = _standardise(meas, ds, log)
    meas = _apply_manual_exclusions(meas, ds, log, cfg)

    # Censored measurements never enter the regression value.
    cens = meas["censor"] != "="
    exact = meas[~cens].copy()
    censored = meas[cens].copy()
    has_exact = censored["mol_id"].isin(exact["mol_id"])
    log.drop(censored[has_exact], ds, "censored",
             "censored bound; molecule has uncensored measurements")
    censored_only = censored[~has_exact]
    log.count(ds, "uncensored_measurements", exact)

    # Combine repeated measurements into one value per molecule.
    if cfg.aggregate == "median_log":
        exact["log10_J"] = np.log10(exact["value_J"])
        grp = exact.groupby("mol_id", sort=False)
        agg = grp.agg(
            SMILES=("smiles_raw", "first"),
            log10_J=("log10_J", "median"),
            n_measurements=("log10_J", "size"),
            log10_J_spread=("log10_J", lambda x: float(x.max() - x.min())),
            sources=("source", lambda x: ";".join(sorted(set(x)))),
        ).reset_index()
        agg["IS_J"] = np.power(10.0, agg["log10_J"])
        # Log every row that was merged into another: a repeat within the same
        # source, or the first row of an additional source for that molecule.
        first_of_mol = ~exact.duplicated("mol_id", keep="first")
        first_of_src = ~exact.duplicated(["mol_id", "source"], keep="first")
        log.drop(exact[~first_of_src], ds, "within_source_duplicate",
                 "repeat measurement, merged into molecule median (log10 J)")
        log.drop(exact[first_of_src & ~first_of_mol], ds, "cross_source_duplicate",
                 "molecule also in another source, merged into median (log10 J)")
    elif cfg.aggregate == "first":
        order = {s: i for i, s in enumerate(cfg.source_priority)}
        exact["_p"] = exact["source"].map(order)
        exact = exact.sort_values(["_p"], kind="stable")
        dup = exact.duplicated("mol_id", keep="first")
        log.drop(exact[dup], ds, "duplicate_keep_first", "duplicate; kept first by source priority")
        kept = exact[~dup]
        agg = pd.DataFrame({
            "mol_id": kept["mol_id"].values, "SMILES": kept["smiles_raw"].values,
            "IS_J": kept["value_J"].values, "log10_J": np.log10(kept["value_J"].values),
            "n_measurements": 1, "log10_J_spread": 0.0, "sources": kept["source"].values,
        })
    else:
        raise ValueError(f"unknown aggregate: {cfg.aggregate}")

    reg = agg.copy()
    reg["val"] = np.log(reg["IS_J"])  # target is ln(J), as in the paper
    reg["censored"] = False
    log.count(ds, "final_regression", reg.assign(source=reg["sources"]), unit="molecules")

    # Classification set
    cls = reg.copy()
    if cfg.keep_unambiguous_censored_for_classification and len(censored_only):
        co = censored_only.copy()
        fixed = co.apply(lambda r: _censored_class_is_fixed(r["censor"], r["value_J"]), axis=1)
        log.drop(co[~fixed], ds, "censored",
                 "censored-only molecule; bound does not fix its class")
        co = co[fixed]
        # one row per molecule; if several bounds, all fix the class, take the first
        dup = co.duplicated("mol_id", keep="first")
        log.drop(co[dup], ds, "censored_duplicate",
                 "further censored bound for a censored-only molecule; first bound kept")
        co = co[~dup]
        log.count(ds, "censored_only_kept_for_classification", co, unit="molecules")
        extra = pd.DataFrame({
            "mol_id": co["mol_id"].values, "SMILES": co["smiles_raw"].values,
            "IS_J": co["value_J"].values, "log10_J": np.log10(co["value_J"].values),
            "n_measurements": 1, "log10_J_spread": 0.0, "sources": co["source"].values,
            "val": np.nan, "censored": True,
        })
        cls = pd.concat([cls, extra], ignore_index=True)
    else:
        log.drop(censored_only, ds, "censored", "censored-only molecule")
    for name, cuts in CLASS_CUTOFFS.items():
        cls[name] = [_class_of(v, cuts) for v in cls["IS_J"]]
    log.count(ds, "final_classification", cls.assign(source=cls["sources"]), unit="molecules")

    return reg, cls
