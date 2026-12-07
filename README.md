# Foundation models for energetic materials

This repository benchmarks frozen molecular foundation-model embeddings for low-data prediction of energetic-material properties. The tasks are crystal density, solid-state heat of formation, and impact sensitivity for molecular energetic materials.

## Benchmark

The molecular representations are:

- CheMeleon, MolCLR and MACE-OFF (large) embeddings
- Morgan (ECFP4) fingerprints
- Quayle hand-crafted energetic-material descriptors
- Two controls: all RDKit 2D descriptors, and MACE-OFF with random weights

Regression (crystal density, heat of formation, impact sensitivity) uses linear, random forest, XGBoost and MLP heads. Impact-sensitivity classification (binary to quinary schemes) uses SVC, logistic regression, random forest, LightGBM, naive Bayes and XGBoost heads.

Each model is evaluated on 25 random 80/20 splits and 25 cluster splits, with hyper-parameters chosen by 5-fold CV on the training set. Cluster splits group molecules into k = 10 clusters (ECFP4, TruncatedSVD, k-means) and hold out whole clusters until about 20% of molecules are in the test set.

## Getting started

The CheMeleon and MolCLR checkpoints are stored with Git LFS, so install Git LFS before cloning (or run `git lfs pull` after cloning):

```bash
git lfs install
git clone https://github.com/CABackman/fm-4-em.git
cd fm-4-em
```

Everything runs on CPU in a single conda env, `fm4em-cpu`, pinned to the versions used for the paper:

```bash
conda create -n fm4em-cpu --file env/conda-linux-64.lock
conda run -n fm4em-cpu pip install --no-deps -r env/pip-lock.txt

# check: computes every representation for a few molecules and compares
# against the stored embeddings in 02_EMBEDDINGS/CD
conda run -n fm4em-cpu python env/verify_env.py
```

`environment.yml` holds the loose spec the lockfiles were solved from. The MACE-OFF weights are not in the repository; `mace-torch` downloads them the first time they are used.

## Reproducing the results

Run from the repository root, in the `fm4em-cpu` env. The cleaned datasets, splits and representations are already in the repository, so steps 1–3 are only needed to rebuild them.

```bash
# 1. clean the raw data -> 01_DATASETS/<CD|HOF|IS>/, 08_CLASSIFICATION/01_DATASETS/
python 05_PY_SCRIPTS/build_datasets.py

# 2. compute representations -> 02_EMBEDDINGS/
python 05_PY_SCRIPTS/compute_embeddings.py
python 05_PY_SCRIPTS/compute_baseline_representations.py

# 3. make the random and cluster splits and CV folds
python 05_PY_SCRIPTS/make_splits.py

# 4. train every model (restartable; only missing runs are done)
python 05_PY_SCRIPTS/run_all.py --dry-run     # count the tasks
python 05_PY_SCRIPTS/run_all.py               # uses all cores; --workers N to limit

# 5. collect results -> 07_OUTPUTS/results/
python 05_PY_SCRIPTS/collect_results.py

# 6. paper tables and figures -> figures/main/, figures/esi/
python 05_PY_SCRIPTS/cluster_quality.py      # needed for the silhouette figure
for f in 05_PY_SCRIPTS/paper/t*.py 05_PY_SCRIPTS/paper/fig*.py; do python "$f"; done
```

Each training run writes `summary.json` and `provenance.json` (git commit, package versions, command line) to `07_OUTPUTS/`. `05_PY_SCRIPTS/paper/README.md` maps each script to its table or figure and describes the statistics.

## Repository contents

- `01_DATASETS/`: raw and cleaned datasets, cleaning log, split indices
- `02_EMBEDDINGS/`: precomputed representations
- `04_FM_CPS/`: CheMeleon and MolCLR checkpoints (Git LFS) and MolCLR model code
- `05_PY_SCRIPTS/`: pipeline scripts; `paper/` makes the tables and figures
- `06_NOTEBOOKS/`: original exploratory notebooks
- `08_CLASSIFICATION/`: IS classification datasets, splits and representations
- `modules/`: shared code (featurisers, models, splits)
- `env/`: lockfiles and environment check
- `figures/`: generated tables and figures
- `07_OUTPUTS/`: model outputs (not tracked)

## Licence

Code written for this repository is MIT (`LICENSE`). `modules/HQ_featureextractor.py` is GPL-3.0 (`LICENSES/GPL-3.0.txt`). MACE-OFF weights are under the Academic Software License (non-commercial use only) and are not redistributed here. Third-party data, models and code are listed in `THIRD_PARTY_LICENSES.md`.

## Citation

Code and data archive: Zenodo, DOI to be added.

## Paper Abstract & Link
**DOI**: https://doi.org/10.5281/zenodo.24934909


**Abstract**:
Abstract: This study evaluates the performance of off-the-shelf foundation model embeddings provided by \texttt{CheMeleon}, \texttt{MolCLR}, and \texttt{MACE-OFF} to predict energetic material properties from sparse datasets. Models were trained to predict crystal density, heat of formation and impact sensitivity from SMILES strings, with performance benchmarked against Morgan fingerprints, general-purpose RDKit 2D descriptors, EM-specific hand-crafted descriptors and a randomly initialised \texttt{MACE-OFF} model. The results give a mixed picture of transfer. \texttt{MACE-OFF} showed the strongest overall performance in numerical regression tasks, but the randomly initialised model ranked second, indicating that much of this performance comes from the 3D molecular input and architecture, with pre-training giving a modest but statistically significant improvement. The 2D foundation models ranked below the general-purpose RDKit 2D descriptors. Heat of formation was found to be the most predictable property (\(R^2=0.79\)), followed by crystal density (\(R^2=0.54\)) and impact sensitivity (\(R^2=0.49\)). Under more demanding cluster-based data splitting, performance decreased for all representations and most were not significantly different from the best, giving no clear generalisation advantage for pretrained embeddings. When impact sensitivity was recast as a classification task, \texttt{MACE-OFF} gave the highest balanced accuracy in all four schemes (0.79 for binary and 0.63 for ternary), with pre-training giving a significant improvement in the binary scheme only. In terms of absolute errors, the models underperform machine learning models trained on larger, more directly relevant datasets for crystal density and impact sensitivity, indicating that frozen foundation model embeddings are best viewed as a low-data baseline for early-stage screening rather than a state-of-the-art energetic material property predictor. 


