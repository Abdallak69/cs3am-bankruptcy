# CS3AM: Bankruptcy Early Warning

Group coursework for CS3AM (Artificial Intelligence and Machine Learning), University of Reading, by Abdalla Khedr, Cameron Jones and Zackary Boudekak.

The project tests whether XGBoost and a PyTorch multilayer perceptron (MLP) predict corporate bankruptcy one year ahead better than the Altman Z' score. Five scorers are compared on the same data and folds: the original Z', a refitted Z', a logistic regression on all 64 ratios, XGBoost and the MLP.

## Where to start

* **Report:** the PDF in the top folder of the zip.
* **Dataset:** `data/raw/` holds the five UCI ARFF files; `data/splits/` holds the frozen training and test indices.
* **Code:** every step is a documented module in `src/` (see Repository layout); the three notebooks in `notebooks/` call it in order. The notebooks in the zip were executed before submission, so their outputs can be read without running anything.
* **Numbers:** every table and figure in the report is generated from the files in `results/` and collected in `results/REPORT_NUMBERS.md`. Every method decision, with its reason and commit, is in `docs/decision_log.md`.

There are three levels of checking, from quickest to most complete:

| Check | What it does | Time on a laptop CPU |
|---|---|---|
| 1. Results only | Run `notebooks/03_results.ipynb`: rebuilds every results table, Figures 2 to 4 and `REPORT_NUMBERS.md` from the saved models and test output | a few seconds |
| 2. Tests | Run `pytest`: unit tests and leakage checks for every module | about 3 minutes |
| 3. Full rerun | Retrain every scorer and rebuild every output (see How to run) | about 45 minutes |

Set up the environment first (next section). On macOS, run `export OMP_NUM_THREADS=1` in the same shell before any of the three (see How to run for why).

## Setup

Requires Python 3.11. On macOS, XGBoost also needs the OpenMP runtime (`brew install libomp`; on Apple Silicon this must be the native Homebrew in `/opt/homebrew`).

From the project folder:

```bash
python3.11 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt -r requirements_dev.txt
export OMP_NUM_THREADS=1         # macOS; harmless elsewhere
pytest
```

All package versions are pinned. Seeds, paths, the published raw counts and the split and cross validation settings live in `config.yaml` and are read through `src/config.py`; the nominated seed is 42.

The frozen models, the single test run and the final clean rerun were produced on an Apple M2 Pro running macOS 26.6 with Python 3.11.15. On that setup the full rerun reproduces every committed output, with one known exception described under How to run.

## Dataset

Polish Companies Bankruptcy, UCI Machine Learning Repository: https://archive.ics.uci.edu/dataset/365/polish+companies+bankruptcy+data

* Five ARFF files in `data/raw/`. The main experiment uses `5year.arff`: 5,910 statements with 410 bankrupt in the raw file, and 5,850 with 408 bankrupt after duplicate removal (the figures used in the report).
* File numbering runs opposite to the horizon: `5year.arff` is the one year horizon and `1year.arff` the five year horizon.
* `load.py` checks each file against the published UCI counts, removes exact duplicate rows before the split and logs the count. Each row keeps its position in the raw file as `row_id`.
* `split.py` made one stratified 80/20 split of each deduplicated file (seed 42) and wrote the training and test `row_id`s to `data/splits/`. The split is frozen: `write_splits` refuses to overwrite existing files. Preprocessing, the models and cross validation read the training indices only, through `load_training_set`.
* Credit: Tomczak, S. (2016), Polish Companies Bankruptcy, UCI Machine Learning Repository, DOI 10.24432/C5F600, CC BY 4.0.

## How to run

torch and xgboost each ship their own OpenMP runtime, and on macOS the two clash when both are loaded in one process (a hang or a segmentation fault). Before anything that loads both, such as SHAP, `03_results.ipynb` or the full test suite, set one OpenMP thread in the same shell, and start Jupyter from that shell:

```bash
export OMP_NUM_THREADS=1
```

`tests/conftest.py` sets it for pytest automatically.

### Results only

```bash
jupyter notebook notebooks/03_results.ipynb      # or: jupyter nbconvert --to notebook --execute --inplace notebooks/03_results.ipynb
```

It reads the saved files in `results/` (frozen models, calibrators, thresholds, stability, SHAP output and the single test run's `results/test/`) and never scores the test set.

### Full rerun

The test set was scored once, at commit 5207057 (git tag `model_freeze`), and its output is in `results/test/`. A full rerun retrains and rebuilds everything else; it does not score the test set again, and `evaluate.run_test` refuses to run while `results/test/` holds output.

Retraining overwrites the committed files in `results/`, so run it in a copy of the project folder if the originals should be kept for comparison. From the project folder:

```bash
export OMP_NUM_THREADS=1

# Exploratory analysis: Figure 1, appendix figures, results/metrics/eda_summary.json
jupyter nbconvert --to notebook --execute --inplace notebooks/01_eda.ipynb

# Baselines: original Z', refitted Z', logistic regression (about 20 seconds)
python -c "from src.baselines import run_baselines; from src.preprocess import make_preprocessor; run_baselines('5year', make_preprocessor)"

# XGBoost and the MLP
python -m src.xgb_model search      # 40 configurations on 5year, freeze the best
python -m src.xgb_model final       # refit on the 5year training rows, seeds 42 to 46
python -m src.xgb_model e2          # frozen configuration on 1year to 4year, seed 42
python -m src.xgb_model stability   # out of fold PR AUC on seeds 42 to 46
python -m src.mlp_model search      # 30 configurations, then the scaler choice (about 15 minutes)
python -m src.mlp_model final
python -m src.mlp_model e2
python -m src.mlp_model stability
python -m src.mlp_model curves      # MLP training curves (appendix)

# Platt calibration and cost thresholds for all five scorers
python -m src.calibrate

# SHAP drivers and Figure 4 (about 10 minutes)
python -c "
import joblib
from src.config import load_config
from src.evaluate import frozen_model_path
from src.explain import run_shap
c = load_config()
run_shap('5year', {m: joblib.load(frozen_model_path('5year', m, c)) for m in ('xgboost', 'mlp')}, c)"

# Tables, cross validation summary and results
jupyter nbconvert --to notebook --execute --inplace notebooks/02_models.ipynb
jupyter nbconvert --to notebook --execute --inplace notebooks/03_results.ipynb
```

`notebooks/02_models.ipynb` shows the saved cross validation, stability and calibration results; it retrains only if `RETRAIN = True` is set in its second cell, which runs the same steps as the commands above.

**XGBoost search.** The search resumes from `results/metrics/5year_xgboost_search.json`, so with the committed file it reloads the 40 scored configurations and freezes the same one (configuration 12). Deleting that file reruns the search from scratch. The committed search ran on a Windows machine; XGBoost results are not bit identical across platforms, and a fresh search on the macOS machine ranks configuration 38 first by 0.0001 mean PR AUC (a near tie). The report keeps configuration 12, which was frozen before the test run, and discloses this in Section 7 and Appendix H. Every other output, including the MLP, reproduces exactly on the macOS machine; the MLP model files differ in their pickle bytes only, and their scores are identical.

## Documentation

* `docs/decision_log.md`: every decision with its reason and commit.
* `docs/technical_reference.md`: the method as built and run, section by section, with the file behind each number.
* `docs/plan_vs_implementation.md`: the project plan item by item against the implementation, including where the plan changed and why.
* `results/REPORT_NUMBERS.md`: every results table used in the report, generated by `src/results.py`.

## Repository layout

```
data/raw/            five ARFF files
data/splits/         frozen training and test indices (do not edit)
src/config.py        project root and config.yaml loader
src/load.py          loading, label decoding, count checks, duplicate removal
src/split.py         frozen stratified 80/20 split, seed 42; shared CV folds
src/preprocess.py    preprocessing pipeline
src/baselines.py     original Z', refitted Z', logistic regression
src/xgb_model.py     XGBoost
src/mlp_model.py     PyTorch MLP
src/evaluate.py      metrics, bootstrap, hypothesis tests, single test run
src/calibrate.py     Platt calibration and cost thresholds
src/figures.py       Figures 2 and 3, MLP training curves
src/explain.py       SHAP and Figure 4
src/eda.py           exploratory data analysis, Figure 1 and appendix figures
src/results.py       results tables, figures and REPORT_NUMBERS.md from saved files
notebooks/           01_eda, 02_models, 03_results
results/             models, out of fold predictions, calibration, test output, metrics, figures
tests/               unit and leakage tests for every module in src/
docs/                decision log, technical reference, plan against implementation
config.yaml          seeds, paths, split, cross validation and search settings
```

## Evaluation rules

These rules keep the test set clean; `tests/test_test_indices_guard.py` enforces the first.

1. Only `evaluate.py` reads the test indices. The test set was scored once, on 2 December 2026, at commit 5207057 (git tag `model_freeze` in the repository). Everything else loads data through `load_training_set`; no other module or notebook calls `split_file`, which can rebuild the test indices.
2. Every transform, calibrator and cost threshold is fitted on training data only; within cross validation, on each fold's fitting rows only.
3. The five data files are never pooled.
4. Borrowed code carries a source comment.
