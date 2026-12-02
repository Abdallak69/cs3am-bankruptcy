# CS3AM: Bankruptcy Early Warning

Group coursework for CS3AM (Artificial Intelligence and Machine Learning), University of Reading.

The project tests whether XGBoost and a PyTorch neural network predict corporate bankruptcy one year ahead better than the Altman Z' score. Both models are compared against five scorers in total: original Z', refitted Z', logistic regression on all 64 ratios, XGBoost and an MLP.

**Team:** Abdalla, Cameron and Zack
**Deadline:** Fri 4 Dec 2026, noon (group submission on Thu 3 Dec)

## Dataset

Polish Companies Bankruptcy, UCI Machine Learning Repository
https://archive.ics.uci.edu/dataset/365/polish+companies+bankruptcy+data

* Five ARFF files in `data/raw/`. The main experiment uses `5year.arff` (5,910 statements, 410 bankrupt within one year).
* File numbering runs opposite to the horizon: `1year.arff` is the 5 year horizon.
* `load.py` checks each file against the published UCI counts, removes exact duplicate rows before the split and logs the count. Each row keeps its position in the raw file as `row_id`.
* `split.py` makes one stratified 80/20 split of each deduplicated file (seed 42) and writes the training and test `row_id`s once to `data/splits/`. Preprocessing, the models and cross validation get their data from `load_training_set`, which reads the training indices only.
* Credit: Tomczak, S. (2016), Polish Companies Bankruptcy, UCI Machine Learning Repository, DOI 10.24432/C5F600, CC BY 4.0.

## Setup

Requires Python 3.11. On macOS, XGBoost also needs the OpenMP runtime from Homebrew (`brew install libomp`; on Apple Silicon this must be the native Homebrew in `/opt/homebrew`).

For a new clone, from the repository root:

```bash
python3.11 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt -r requirements_dev.txt
nbstripout --install             # strips notebook outputs on commit
pytest
```

Nominated machine for freeze, test run and final rerun: Abdalla's MacBook Pro (Apple M2 Pro, macOS 26.6), Python 3.11.15

Seeds, paths, published raw counts, split and cross validation settings live in `config.yaml` and are read through `src/config.py`.

## How to run

torch and xgboost each ship their own OpenMP runtime, and on macOS the two clash when both are loaded in one process (a hang or a segmentation fault). Before anything that loads both, such as SHAP, the test run, `03_results.ipynb` or the full test suite, set one OpenMP thread in the same shell:

```bash
export OMP_NUM_THREADS=1
```

`tests/conftest.py` sets it for pytest. Start Jupyter from a shell where it is exported.

The models are trained from the command line, from the repository root:

```bash
python -m src.xgb_model search   # 40 configurations on 5year, freeze the best
python -m src.xgb_model final    # refit on 5year training rows, seeds 42 to 46
python -m src.xgb_model e2       # frozen configuration on 1year to 4year, seed 42
python -m src.mlp_model search   # 30 configurations, then the scaler choice
python -m src.mlp_model final
python -m src.mlp_model e2
```

Then run the notebooks in order:

1. `notebooks/01_eda.ipynb`: exploratory data analysis
2. `notebooks/02_models.ipynb`: training and cross validation for all five scorers
3. `notebooks/03_results.ipynb`: results tables, Figures 2 and 3 and `results/REPORT_NUMBERS.md`; reproduces every reported number from a clean environment. It reads the saved files only, so it needs the freeze artifacts (models, calibrators, thresholds, stability), the SHAP output and the single test run's `results/test/`; it never scores the test set

Outputs are written to `results/` (metrics as JSON, figures as PNG).

## Repository layout

```
data/raw/            five ARFF files
data/splits/         frozen training and test indices (do not edit)
src/config.py        repository root and config.yaml loader
src/load.py          loading, label decoding, count checks, duplicate removal
src/split.py         frozen stratified 80/20 split, seed 42; shared CV folds
src/preprocess.py    preprocessing pipeline
src/baselines.py     original Z', refitted Z', logistic regression
src/xgb_model.py     XGBoost
src/mlp_model.py     PyTorch MLP
src/evaluate.py      metrics, bootstrap, hypothesis tests, single test run
src/calibrate.py     Platt calibration and cost thresholds
src/figures.py       Figures 2 and 3
src/explain.py       SHAP and Figure 4
src/eda.py           exploratory data analysis and Figure 1
src/results.py       results tables, figures and REPORT_NUMBERS.md from saved files
notebooks/           01_eda, 02_models, 03_results
results/             models, out of fold predictions, calibration, test output, metrics, figures
tests/               unit and leakage tests for every module in src/
docs/decision_log.md decisions and reasons
```

## Rules

1. Only `evaluate.py` reads the test indices. The test set is scored once, on Wed 2 Dec, at the `model_freeze` tag. Everything else loads data through `load_training_set`; no other module or notebook may call `split_file`, which can rebuild the test indices.
2. Every transform, calibrator and cost threshold is fitted on training data only.
3. The five data files are never pooled.
4. All changes reach `main` through a pull request reviewed by Abdalla (or Cameron as deputy).
5. Branches are named `owner/topic`. Borrowed code carries a source comment.