"""Build the cleaned CD, HOF and IS datasets plus a full cleaning log.

    python 05_PY_SCRIPTS/build_datasets.py              # writes into the repo
    python 05_PY_SCRIPTS/build_datasets.py --out /tmp/x # writes elsewhere

Outputs (relative to --out, default repo root):
    01_DATASETS/CD/CD.csv, 01_DATASETS/HOF/HOF.csv, 01_DATASETS/IS/IS.csv
    08_CLASSIFICATION/01_DATASETS/combined_IS_dataset.csv
    01_DATASETS/cleaning/dropped_records.csv   one row per removed/merged record
    01_DATASETS/cleaning/cleaning_counts.csv   counts per dataset / step / source
    01_DATASETS/cleaning/cleaning_counts.md    the same, as tables for the paper
    01_DATASETS/cleaning/provenance.json

Representation failures (e.g. MACE-OFF) are handled later, in
compute_embeddings.py, which removes such molecules from every representation.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from modules.preprocessing import CleaningConfig, CleaningLog, build_cd, build_hof, build_is  # noqa: E402
from modules.provenance import write_provenance  # noqa: E402

RAW_DIR = REPO_ROOT / "01_DATASETS"


def counts_table(records: pd.DataFrame, counts: pd.DataFrame) -> str:
    """Markdown tables: rows = cleaning step, columns = source."""
    out = []
    for ds in counts["dataset"].unique():
        c = counts[counts["dataset"] == ds]
        raw = c[c["step"] == "raw"].iloc[0]
        srcs = [k[2:] for k in c.columns if k.startswith("n_") and raw.get(k, 0) > 0]
        r = records[records["dataset"] == ds] if len(records) else records
        rows = [["raw records"] + [int(raw.get(f"n_{s}", 0)) for s in srcs] + [int(raw["total"])]]
        if len(r):
            for step, sub in r.groupby("step", sort=False):
                vc = sub["source"].value_counts()
                rows.append([f"− {step}"] + [int(vc.get(s, 0)) for s in srcs] + [len(sub)])
        for fin in c[c["step"].str.startswith("final") |
                     (c["step"] == "censored_only_kept_for_classification")].itertuples():
            per_src = ([int(getattr(fin, f"n_{s}", 0) or 0) for s in srcs]
                       if fin.step == "censored_only_kept_for_classification" else [""] * len(srcs))
            label = ("+ censored-only molecules, classification only"
                     if fin.step == "censored_only_kept_for_classification" else f"= {fin.step} (molecules)")
            rows.append([label, *per_src, int(fin.total)])
        hdr = ["step", *srcs, "total"]
        out.append(f"### {ds}\n")
        out.append("| " + " | ".join(hdr) + " |")
        out.append("|" + "---|" * len(hdr))
        out += ["| " + " | ".join(str(x) for x in row) + " |" for row in rows]
        out.append("")
    out.append("Merged rows (duplicates) are combined into one molecule value, not discarded "
               "as data. Final counts are molecules; earlier rows are records.")
    return "\n".join(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=REPO_ROOT)
    ap.add_argument("--aggregate", choices=["median_log", "first"], default="median_log")
    ap.add_argument("--no-censored-classification", action="store_true")
    ap.add_argument("--no-manual-exclusions", action="store_true")
    args = ap.parse_args()

    cfg = CleaningConfig(
        aggregate=args.aggregate,
        keep_unambiguous_censored_for_classification=not args.no_censored_classification,
        manual_exclusions_csv=None if args.no_manual_exclusions else RAW_DIR / "manual_exclusions.csv",
    )
    log = CleaningLog()
    cd = build_cd(RAW_DIR, log, cfg)
    hof = build_hof(RAW_DIR, log, cfg)
    is_reg, is_cls = build_is(RAW_DIR, log, cfg)

    out = args.out
    targets = {
        out / "01_DATASETS/CD/CD.csv": cd,
        out / "01_DATASETS/HOF/HOF.csv": hof,
        out / "01_DATASETS/IS/IS.csv": is_reg,
        out / "08_CLASSIFICATION/01_DATASETS/combined_IS_dataset.csv": is_cls,
    }
    for path, df in targets.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(path, index=False)
        print(f"{path.relative_to(out)}: {len(df)} molecules")

    clean_dir = out / "01_DATASETS/cleaning"
    clean_dir.mkdir(parents=True, exist_ok=True)
    records, counts = log.records_frame(), log.counts_frame()
    records.to_csv(clean_dir / "dropped_records.csv", index=False)
    counts.to_csv(clean_dir / "cleaning_counts.csv", index=False)
    (clean_dir / "cleaning_counts.md").write_text(counts_table(records, counts) + "\n")
    write_provenance(clean_dir, extra={"config": {k: str(v) for k, v in vars(cfg).items()}})
    print((clean_dir / "cleaning_counts.md").read_text())


if __name__ == "__main__":
    main()
