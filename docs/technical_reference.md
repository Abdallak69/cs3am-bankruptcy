# Technical reference for the report

What was built and run, in the order of the report sections, with the file
that holds each number. Every number here is copied from a file in `results/`
(most of them through `results/REPORT_NUMBERS.md`, which `src/results.py`
generates); if a file and this page ever disagree, the file is right. The
reasons behind each choice are in `docs/decision_log.md`; how the
implementation compares with the project plan is in
`docs/plan_vs_implementation.md`.

Contents: 1 Data · 2 Exploratory analysis · 3 Preprocessing · 4 Validation
design · 5 Baselines · 6 XGBoost · 7 MLP · 8 Calibration and cost thresholds
· 9 Freeze and the single test run · 10 Evaluation measures and tests ·
11 Results · 12 SHAP · 13 Reproducibility · 14 Limitations to state ·
15 References used in the code.

## 1 Data

- **Source:** Polish Companies Bankruptcy, UCI Machine Learning Repository
  (Tomczak, 2016, DOI 10.24432/C5F600, CC BY 4.0), the five ARFF files in
  `data/raw/`. The files are never pooled.
- **Horizon:** file numbering runs opposite to the horizon. `5year.arff` holds
  statements followed by bankruptcy within 1 year (main experiment, E1);
  `1year.arff` holds those followed within 5 years.
- **Checks and duplicates (`src/load.py`):** every file is checked against the
  published counts, then exact duplicate rows are removed before any split.
  Duplicates are all 64 ratios and the label equal, with missing values in
  the same places. Rows with equal ratios but different labels would be
  kept; none exist.

| File | Horizon | Raw rows (bankrupt) | Duplicates removed | After removal (bankrupt) | Bankrupt share | Training (bankrupt) | Test (bankrupt) |
|---|---|---|---|---|---|---|---|
| 5year | 1 year | 5,910 (410) | 60 | 5,850 (408) | 6.97% | 4,680 (326) | 1,170 (82) |
| 4year | 2 years | 9,792 (515) | 82 | 9,710 (513) | 5.28% | 7,768 (410) | 1,942 (103) |
| 3year | 3 years | 10,503 (495) | 87 | 10,416 (493) | 4.73% | 8,332 (394) | 2,084 (99) |
| 2year | 4 years | 10,173 (400) | 90 | 10,083 (398) | 3.95% | 8,066 (318) | 2,017 (80) |
| 1year | 5 years | 7,027 (271) | 82 | 6,945 (271) | 3.90% | 5,556 (217) | 1,389 (54) |

Source: `results/metrics/eda_summary.json` (class_balance). Test counts are
rows after removal minus training rows; the test indices themselves are read
only by `src/evaluate.py`.

- **Split (`src/split.py`):** one stratified 80/20 split per file, seed 42,
  written once to `data/splits/`. `split.py` refuses to overwrite it.
- **Class weight:** negatives over positives in the 5year training split is
  13.36 (the plan estimated about 13.4 before duplicate removal); 24.6 in
  1year.

## 2 Exploratory analysis (report Section 3, Figure 1)

- `src/eda.py`, run from `notebooks/01_eda.ipynb`. Class balance uses the
  labels of whole files; every statistic about the ratios uses the 5year
  training rows only.
- **Figure 1** (`results/figures/figure1_class_balance_missingness.png`): the
  bankrupt share by file, and the missing share of each ratio on the 5year
  training rows (infinite values counted as missing, as the preprocessor
  does), with the 5% indicator threshold.
- **Missing values (5year training rows):** Attr37 is missing in 42.7% of
  rows and Attr27 in 6.8%; these are the only two ratios above 5%, so they
  get missingness indicators. Attr45 and Attr60 are next, at 4.5%. Every
  other ratio is missing in at most 2.3% of rows.
- **Infinite values:** none in the training rows after loading.
- **Skew:** 63 of the 64 ratios have an absolute skew above 10; the largest
  are about 68 (Attr35, Attr48, Attr22, Attr21, Attr11). This is the case for
  winsorising and for the MLP's quantile scaler (Section 7).
- **After winsorising** (appendix figure `appendix_skew_5year.png`): the
  median absolute skew falls from 50.3 to 2.6, but 52 of the 64 ratios still
  have an absolute skew above 1, which is the case for the MLP's quantile
  scaler (Section 7).
- **Correlation** (`appendix_correlation_5year.png`): 32 pairs of ratios have
  an absolute Spearman correlation above 0.95 on the winsorised training
  rows; the filter drops 17 ratios (Section 3), marked in red.
- **Altman inputs by class** (`appendix_altman_by_class_5year.png`): median
  survived against bankrupt Attr3 0.231 against −0.007, Attr6 0.000 against
  −0.017, Attr7 0.062 against −0.067, Attr8 1.238 against 0.367; Attr9
  (sales / total assets) barely separates the classes (1.138 against 1.181).
- Full tables: `results/metrics/eda_summary.json`.

## 3 Preprocessing (report Section 4)

`src/preprocess.py`, `RatioPreprocessor`, the same object for every scorer.
It is fitted on the fitting rows of each fold only (and on all training rows
for the final models); it never sees labels. Steps, in order:

1. Infinite values to missing.
2. A 0/1 missingness indicator for each ratio missing in more than 5% of the
   fitting rows.
3. Median imputation (training medians).
4. Winsorising at the 1st and 99th percentiles of the imputed fitting rows.
5. Correlation filter: for each pair with absolute Spearman correlation above
   0.95 on the winsorised rows, drop the ratio with the larger missing share
   (the later column on a tie). The five Altman inputs (Attr3, Attr6, Attr7,
   Attr8, Attr9) are never dropped; their partner goes instead.
6. No scaling here. Each scorer adds its own: StandardScaler for both
   logistic regressions; StandardScaler or a QuantileTransformer for the MLP
   (Section 7); none for XGBoost or the original Z'.

On the full 5year training set the filter keeps 47 of the 64 ratios (drops
Attr1, 2, 10, 11, 14, 17, 18, 23, 26, 31, 32, 47, 48, 52, 54, 61, 63) and adds
2 indicators (Attr27, Attr37), so XGBoost and the MLP see 49 inputs. The same
pipeline fitted on 1year training rows keeps 43 ratios and flags Attr21 and
Attr37: the kept set is learned per file, as E2 requires.

## 4 Validation design (report Section 7)

- **Folds (`split.cv_folds`):** stratified 5-fold cross validation repeated 3
  times on the training rows, seed 42; the same 15 folds for all five
  scorers, so their out of fold (OOF) predictions are paired row by row.
- **Early stopping (`split.inner_split`):** a stratified 15% of each fold's
  fitting rows, seed 42; the fold being scored is never used for stopping.
- **OOF format (`evaluate.save_oof_predictions`):** one CSV per file and
  scorer in `results/oof/` with row_id, label, scorer, repeat, fold and the
  uncalibrated score (higher = riskier); `validate_oof_predictions` checks
  every fold against `cv_folds`.
- **Selection metric:** mean PR AUC (average precision) over the 15 folds,
  with ties to the earlier draw or smaller C.
- **Final refits:** on all training rows of a file, with the iteration count
  fixed at the median best iteration of the CV folds and no early stopping.

## 5 Baselines (`src/baselines.py`)

| Scorer | Model | Tuned | Chosen |
|---|---|---|---|
| Original Z' | Z' = 0.717·Attr3 + 0.847·Attr6 + 3.107·Attr7 + 0.420·Attr8 + 0.998·Attr9 on the preprocessed ratios; score −Z' | nothing (preprocessor only) | n/a |
| Refitted Z' | logistic regression on the five Altman inputs, standardised, L2, balanced class weight | C in {0.01, 0.1, 1, 10} | C = 10 |
| Logistic | logistic regression on all 49 preprocessed columns, standardised, L2, balanced class weight | C in {0.01, 0.1, 1, 10} | C = 0.01 |

Mean CV PR AUC by C (decision log, 30 Nov): refitted Z' 0.2999, 0.3006,
0.3007, 0.3007 (flat); logistic 0.4431, 0.4340, 0.4310, 0.4299 (the
strongest penalty, at the edge of the grid). Original Z' is computed on
imputed and winsorised inputs so every row has a score; for extreme or
incomplete firms it is therefore not exactly the published score, and
Altman's zones (1.23, 2.90) hold only approximately.

## 6 Model 1: XGBoost (report Section 5; `src/xgb_model.py`)

- **Search:** 40 distinct configurations drawn with seed 42 from the plan's
  space: class weighting (scale_pos_weight = negatives / positives of the
  rows trained on, or 1), max_depth 3 to 6, learning_rate 0.01, 0.03, 0.1,
  subsample 0.7, 0.85, 1.0, colsample_bytree 0.5, 0.7, 1.0, min_child_weight
  1, 5, 10; tree_method hist, up to 2,000 trees.
- **Inside each fold:** the preprocessor is fitted on all fitting rows; the
  inner split holds out 15% for early stopping on aucpr with patience 50
  rounds; the fold is scored with the best round.
- **Frozen (configuration 12 of the draw):** class_weighting false, max_depth
  6, learning_rate 0.03, subsample 0.85, colsample_bytree 0.7,
  min_child_weight 1. n_trees = 210, the median best round over the 15 folds
  (fold values 65 to 456). CV PR AUC 0.757 ± 0.027, ROC AUC 0.951 ± 0.007.
  Files: `results/metrics/5year_xgboost_{search,frozen,cv}.json`.
- **Final models:** refitted on all 5year training rows with exactly 210
  trees, seeds 42 to 46. Saved as `FittedXGBoost`, whose `score` returns the
  log odds (`predict(output_margin=True)`): the seed 42 model at
  `results/models/5year_xgboost.joblib`, the others with a `_seed{N}` suffix.
- **E2:** the frozen configuration and 210 trees refitted on each other
  file's own training rows, seed 42, no retuning (`{stem}_xgboost.joblib`).
- **Class weighting:** although tuned, it was not chosen: the best
  unweighted configuration (0.7568) beat the best weighted one (0.7534), and
  the MLP showed the same (Section 7). PR AUC and ROC AUC judge the ranking
  only, which class weights need not improve.

## 7 Model 2: PyTorch MLP (report Section 6; `src/mlp_model.py`)

- **Network:** 1 to 3 hidden layers of Linear, ReLU and Dropout, then one
  output logit; BCEWithLogitsLoss with pos_weight (negatives / positives, or
  1); AdamW; batch size 256; up to 300 epochs; early stopping on the PR AUC of
  the inner split rows with patience 20, restoring the best epoch's weights.
  Seeds fix Python, NumPy, PyTorch and the batch order.
- **Inside each fold:** the preprocessor and the scaler are fitted on the 85%
  of the fitting rows left after the inner split (not on the stopping rows).
- **Search:** 30 configurations, each setting drawn independently with seed
  42 (all 30 turned out distinct): class weighting, 1 to 3 layers, width 64,
  128, 256, dropout 0.1, 0.3, 0.5, learning rate 0.0001, 0.0003, 0.001,
  weight decay log uniform from 0.00001 to 0.001. The search ran with
  StandardScaler.
- **Scaler choice (fixed rule, 2 Dec):** the winner was rerun on the same 15
  folds with a QuantileTransformer to a normal distribution: mean OOF PR AUC
  0.6630 against 0.5917 with StandardScaler, so the quantile scaler is kept.
- **Frozen (configuration 8):** class_weighting false, 1 hidden layer of 256
  units, dropout 0.5, learning rate 0.001, weight decay 0.000861, quantile
  scaler, n_epochs = 84 (median best epoch of the quantile run; fold values
  41 to 201). CV PR AUC 0.663 ± 0.032, ROC AUC 0.923 ± 0.016. Files:
  `results/metrics/5year_mlp_{search,frozen,cv}.json`.
- **Final models and E2:** as for XGBoost (84 epochs, seeds 42 to 46 on
  5year; seed 42 on each other file). Saved as `FittedMLP` (preprocessor,
  scaler and network), `score` returns the logit.
- **Class weighting:** best unweighted 0.5917 against best weighted 0.5739.
- **Training curves** (appendix, `appendix_mlp_training_curves_5year.png`,
  `python -m src.mlp_model curves`): on an 85/15 split of the training rows
  the early stopping loss is lowest near epoch 20 and then rises while the
  early stopping PR AUC keeps improving to epoch 74 (frozen n_epochs 84): the
  ranking improves while the probabilities grow overconfident, which is why
  early stopping watches PR AUC and the scores are Platt calibrated.
- **Per model tables** for the report's Sections 5 and 6 (search summary and
  the five best configurations of each model) are in
  `results/REPORT_NUMBERS.md`.

## 8 Calibration and cost thresholds (`src/calibrate.py`, `src/evaluate.py`)

- **Platt scaling for every scorer** (fixed on 19 Nov): a logistic
  regression of the label on the score, unpenalised, fitted on the
  concatenated OOF predictions of all three repeats (each training row three
  times). For the original Z' the OOF predictions are −Z' itself.
  Calibrators: `results/calibration/5year_{scorer}_platt.json`.
- **Judging calibration on training data:** cross fitted, each fold
  calibrated by a calibrator fitted on the other folds of its repeat.
  Cross fitted OOF Brier (base rate 0.0648): original Z' 0.0614, refitted Z'
  0.0583, logistic 0.0507, XGBoost 0.0314, MLP 0.0376
  (`results/metrics/5year_calibration_summary.json`; reliability diagram
  `results/figures/reliability_5year.png`, appendix).
- **Cost thresholds:** for miss to false alarm cost ratios 5, 10, 20 and 50,
  each scorer's threshold minimises the expected cost per statement,
  (ratio × missed bankruptcies + false alarms) / statements, over its
  calibrated OOF probabilities. Candidates are every distinct probability
  plus one just above the highest (flag none); a tie takes the higher
  threshold. Files: `results/calibration/5year_{scorer}_thresholds.json`.
- E2 files are not calibrated (rank metrics only, as planned).

## 9 Freeze and the single test run

- **Freeze:** commit 5207057, annotated tag `model_freeze`, Wed 2 Dec.
  `results/model_freeze_manifest.txt` holds the SHA-256 of all 40 frozen
  files (models, calibrators, thresholds, OOF predictions, frozen
  configurations, stability summaries).
- **SHAP** ran after the freeze, on training rows (Section 12).
- **Test run:** `evaluate.run_test()` called once, Wed 2 Dec 13:33 to 13:34
  GMT, in a fresh clone of the tag, OMP_NUM_THREADS=1, Python 3.11.15, macOS
  26.6, Apple M2 Pro. Output committed unchanged in 10940b7:
  `results/test/{1..5}year_predictions.csv` and `metrics.json`. `run_test`
  refuses to run if `results/test/` already holds output.
- **Clean rerun:** `notebooks/03_results.ipynb` from a fresh clone reproduced
  every results file byte for byte (decision log, 2 Dec).

## 10 Evaluation measures and tests (report Section 7)

All test measures come from `evaluate.score_test_set` and `run_test`.

- **Primary:** PR AUC as average precision (scikit-learn
  `average_precision_score`), on uncalibrated scores. Average precision sums
  precision at each recall step instead of interpolating, which can overstate
  the area (decision log, 19 Nov).
- **Secondary:** ROC AUC (uncalibrated); PR AUC divided by the bankrupt share
  (comparable across files); Brier score on the Platt probabilities; recall
  and precision at a 5% false positive rate, read off the ROC curve at the
  lowest threshold whose false positive rate is at most 5% (a description of
  the curve, not a decision threshold).
- **Cost:** expected cost per statement on the test set at each scorer's OOF
  thresholds, against two references: flag no firm (cost = ratio × bankrupt
  share) and flag every firm (cost = non bankrupt share).
- **Bootstrap:** 2,000 resamples stratified by class (each class resampled
  separately with replacement), seed 42 from `config.yaml`, the same resample
  indices for every scorer. Intervals are 95% percentile intervals.
- **H1a to H1c:** the paired bootstrap interval of PR AUC (model minus
  comparator) must lie entirely above zero; six comparisons, no correction,
  no pooled verdict.
- **H2:** XGBoost minus MLP PR AUC interval; verdicts in order: above zero
  "xgboost better"; below zero "mlp better"; lower bound above −0.05
  "xgboost matches"; else "inconclusive". Passes on better or matches.
- **H3:** ROC AUC on 5year minus 1year, independent stratified bootstraps of
  the two test sets (the 5year resamples are those of H1 and H2; the 1year
  ones come from a child seed of 42); passes if the interval lies above zero.
  PR AUC over the bankrupt share is supporting evidence.
- **DeLong:** two sided test of each ROC AUC difference (six H1 pairs and
  XGBoost against the MLP), fast algorithm of Sun and Xu (2014). Supporting
  only; no hypothesis is decided on it.

## 11 Results (report Section 8; appendices)

Source: `results/REPORT_NUMBERS.md` (all tables), `results/test/metrics.json`.

5year test set, 1,170 statements, 82 bankrupt:

| Scorer | PR AUC | ROC AUC | PR AUC / share | Brier | Recall at 5% FPR | Precision at 5% FPR |
|---|---|---|---|---|---|---|
| Original Z' | 0.2587 | 0.7304 | 3.69 | 0.0613 | 0.354 | 0.349 |
| Refitted Z' | 0.3007 | 0.7978 | 4.29 | 0.0587 | 0.378 | 0.365 |
| Logistic | 0.4953 | 0.8877 | 7.07 | 0.0478 | 0.585 | 0.471 |
| XGBoost | 0.8411 | 0.9644 | 12.00 | 0.0244 | 0.829 | 0.557 |
| MLP | 0.7415 | 0.9298 | 10.58 | 0.0318 | 0.756 | 0.535 |

Expected cost per statement at the OOF thresholds (cost ratios 5, 10, 20,
50): XGBoost 0.100, 0.159, 0.220, 0.387; MLP 0.148, 0.217, 0.344, 0.617;
logistic 0.195, 0.253, 0.432, 0.625; refitted Z' 0.255, 0.381, 0.609, 1.043;
original Z' 0.272, 0.454, 0.743, 0.930. At ratio 50 the refitted Z' (1.043)
and original Z' (0.930) do no better than flagging every firm (0.930).

| Hypothesis | Comparison | Difference | 95% interval | Verdict |
|---|---|---|---|---|
| H1a | XGBoost − original Z' | 0.582 | 0.482 to 0.659 | passed |
| H1a | MLP − original Z' | 0.483 | 0.380 to 0.563 | passed |
| H1b | XGBoost − refitted Z' | 0.540 | 0.446 to 0.612 | passed |
| H1b | MLP − refitted Z' | 0.441 | 0.339 to 0.522 | passed |
| H1c | XGBoost − logistic | 0.346 | 0.252 to 0.426 | passed |
| H1c | MLP − logistic | 0.246 | 0.155 to 0.329 | passed |
| H2 | XGBoost − MLP | 0.100 | 0.045 to 0.158 | xgboost better (passed) |
| H3 | XGBoost, ROC AUC 5year − 1year | 0.013 | −0.022 to 0.051 | failed |
| H3 | MLP, ROC AUC 5year − 1year | 0.067 | 0.004 to 0.132 | passed |

- **H3 supporting:** PR AUC over the bankrupt share is higher on 1year than
  on 5year for both models (XGBoost 17.57 against 12.00; MLP 14.66 against
  10.58), but only because its ceiling is 1 / share (14.3 on 5year, 25.7 on
  1year). Raw PR AUC (XGBoost 0.841 against 0.683; MLP 0.742 against 0.570)
  and the normalised PR AUC, (PR AUC − share) / (1 − share) (XGBoost 0.829
  against 0.670; MLP 0.722 against 0.552), favour 5year, as ROC AUC does.
  Report the normalised value next to the plan's measure and explain the
  ceiling (decision log, 2 Dec).
- **DeLong p values:** all six H1 pairs p < 0.001; XGBoost against the MLP
  p = 0.009.
- **E2 (appendix, rank metrics only):** ROC AUC by horizon 1 to 5 years,
  XGBoost 0.964, 0.960, 0.967, 0.940, 0.952; MLP 0.930, 0.898, 0.951, 0.941,
  0.863. The trend is not monotonic; it is described, not tested.
- **CV against test:** test PR AUC is above the CV mean for XGBoost (0.841
  against 0.757) and the MLP (0.742 against 0.663), and close for the
  baselines. The final models train on all training rows rather than 80% of
  them, and one test set of 82 bankruptcies is noisy (interval half widths
  about 0.09 for H1).
- **Five seed stability (appendix):** the frozen configuration on the same
  15 folds with seeds 42 to 46: mean OOF PR AUC 0.7534 ± 0.0017 (XGBoost) and
  0.6604 ± 0.0028 (MLP). The gap between the models is about 30 times the
  seed spread. On their own training rows the final models score 0.9988 ±
  0.0001 and 0.9394 ± 0.0046, which measures the fit only.
- **Interval widths against the plan:** the H2 interval half width is 0.057,
  close to the ±0.05 the plan assumed when it fixed the H2 margin.

## 12 SHAP (report Section 9, Figure 4)

- `src/explain.py`: shap's permutation explainer (shap 0.51) on the raw
  ratios through each model's `score`, so both models are explained on the
  same 64 inputs in their own score units (log odds and logit) and compared
  by rank. 100 background and 500 explained 5year training rows, disjoint,
  seed 42; independent masker; 1,290 evaluations per row (10 forward and
  backward passes). Run once after the freeze, about 13 minutes.
- **Top drivers:** XGBoost Attr21, Attr27, Attr34, Attr46, Attr25; MLP
  Attr34, Attr49, Attr39, Attr46, Attr25. Attr34, Attr46, Attr25, Attr21,
  Attr27, Attr39 and Attr38 are in both top tens.
- **Altman inputs:** none in either top ten. Ranks among 64 (Attr3, 6, 7, 8,
  9): XGBoost 47, 26, 42, 25, 27; MLP 37, 13, 28, 46, 25.
- Files: `results/metrics/5year_{xgboost,mlp}_shap.json`,
  `results/figures/figure4_shap_drivers_5year.png`. The ratio definitions
  (what Attr21 and so on measure) are on the UCI page and need adding in the
  report.

## 13 Reproducibility

- Python 3.11.15, pinned `requirements.txt`, seeds and paths in
  `config.yaml`. Commands in the README; notebooks 01 to 03 call `src/` only.
- **OpenMP:** torch and xgboost each ship a `libomp`; in one process on macOS
  they hang or crash unless `OMP_NUM_THREADS=1` is exported (set for pytest in
  `tests/conftest.py`). Needed for SHAP, the test run and `03_results`.
- **XGBoost across machines:** the XGBoost search, its OOF predictions and
  the frozen configuration were produced on Cameron's Windows machine
  (Anaconda environment), the final models, calibration and test run on the
  nominated Mac. Runs are bit identical on one machine but not across the
  two. The full clean rerun on the Mac (2 Dec) drew the same 40
  configurations and the same top three within 0.003 mean PR AUC, but ranks
  configuration 38 (0.7545) a hair above the frozen 12 (0.7544 there, 0.7568
  on Windows). The frozen choice stands (decision log, 2 Dec); the rerun
  table is in `results/REPORT_NUMBERS.md`.
- **Full clean rerun (2 Dec):** everything else, from the EDA to SHAP and the
  results notebook, reproduced byte for byte in a new environment built from
  the pinned requirements.
- **Submission:** `scripts/make_submission.sh report.pdf` builds the zip from
  the committed tree with the notebooks executed (the repository stores them
  without outputs).
- 180 automated tests (`pytest`) cover leakage rules (fit rows, inner split,
  test index guard), file formats, the hypothesis rules and every runner.

## 14 Limitations to state in the report

- One test set per file: 82 bankruptcies in 5year, 54 in 1year.
- Sampling period differs by class (bankrupt firms 2000 to 2012, survivors
  2007 to 2013), so the models may partly learn the period.
- Tuning on 5year only favours that file, which may overstate horizon decay.
- Original Z' on imputed and winsorised inputs (Section 5).
- The MLP scaler was compared on the search winner only; the search itself
  ran with StandardScaler, so another configuration might have won under the
  quantile scaler.
- Final iteration counts come from models trained on 85% of 80% of the
  training rows; the final refit uses all of them.
- XGBoost fits its preprocessor on all fitting rows of a fold, including the
  early stopping rows (unsupervised statistics only, no labels); the MLP
  excludes them. Neither touches the scored fold or the test set.
- The XGBoost search is not bit reproducible across machines; its top
  configurations are a near tie (Section 13).
- PR AUC over the bankrupt share, the plan's supporting H3 measure, depends
  on prevalence (Section 11).
- No firm identifiers: it cannot be ruled out that statements of the same
  firm sit in both the training and the test rows of a file, which would
  flatter every scorer.
- SHAP values describe the models, not causes; the permutation explainer is
  approximate for models with interactions above second order.

## 15 References

Cited in the code: Altman (1983), the Z' coefficients (`src/preprocess.py`,
`src/baselines.py`); Chen and Guestrin (2016), XGBoost; Platt (1999), Platt
scaling; DeLong, DeLong and Clarke-Pearson (1988) and Sun and Xu (2014), the
DeLong test; the scikit-learn documentation for average precision. Methods
used whose sources are in the plan's reference list but not cited in the
code: Loshchilov and Hutter (2019), AdamW; Srivastava et al. (2014), dropout;
Lundberg and Lee (2017), SHAP; Saito and Rehmsmeier (2015), PR curves on
imbalanced data; Grinsztajn et al. (2022), H2; Tomczak (2016) and Zięba et
al. (2016), the data. Check each against its DOI before it enters the
report.
