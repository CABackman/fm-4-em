# Third-party data, models and code

The MIT licence in `LICENSE` covers code written for this repository only.
The items below keep their original licences and terms. Entries marked
**to confirm** have not yet been checked against the original source.

## Datasets (`01_DATASETS/`)

| File | Content | Source | Licence / terms |
|---|---|---|---|
| `APP2024_original.csv` | Crystal density, HOF (exp), Mathieu h50 values | Appleton et al., 2024 compilation | **to confirm** |
| `Mathieu_dataset_classlabels_ref.csv` | h50 (obs/calc) and properties for 306 compounds | D. Mathieu, published tables | **to confirm** (values taken from a published article) |
| `MANNER_IS.csv` | MARRS impact sensitivity, 1,533 measurements | Marrs et al.; Manner, Cawkwell et al., *Chem. Sci.* 2018, 9, 3649 | **to confirm** (*Chem. Sci.* articles are CC BY; the dataset's own terms need checking) |
| `QU_IS.csv` | Quayle impact sensitivity set | Quayle et al., ML_for_impact_sensitivity_prediction, https://doi.org/10.5281/zenodo.17157808 | GPL-3.0 (licence file in that repository); **confirm** whether it applies to the data |

## Model weights

| Model | Used for | Licence / terms |
|---|---|---|
| CheMeleon (`04_FM_CPS/chemeleon_mp.pt`, tracked with Git LFS) | CheMeleon embeddings | MIT |
| MolCLR (`04_FM_CPS/MolCLR`: pretrained GIN checkpoint and model code, tracked with Git LFS) | MolCLR embeddings | MIT, Copyright (c) 2021 Yuyang Wang (`04_FM_CPS/MolCLR/LICENSE`) |
| MACE-OFF23 large (not redistributed; downloaded by `mace-torch` at run time) | MACE-OFF embeddings | Academic Software License (ASL): academic, non-commercial use only. https://github.com/gabor1/ASL. Code (`mace-torch`) is MIT |

## Code

| File | Origin | Licence |
|---|---|---|
| `modules/HQ_featureextractor.py` | H. Quayle, adapted from J. M. Hemingway and Rein et al.; same code as the GPL-3.0 ML_for_impact_sensitivity_prediction repository | GPL-3.0 (**decide** how to distribute alongside the MIT code) |

Software dependencies and their versions are listed in `environment.yml` and the
lockfiles in `env/`.
