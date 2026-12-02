# Plan against implementation

The project plan (`Plan/CS3AM Project Plan Bankruptcy Early Warning.pdf`,
revision 3, 11 Nov 2026) compared with what was built and run, as of the
single test run on Wed 2 Dec 2026. Status: **Match**, **Changed** (done
differently, with the decision log row), **Cut** (dropped by a logged
decision), **Not done** (still open), or **Outside the repository** (cannot
be checked from the code).

Section A lists every plan item; Section B lists where the plan itself was
wrong, inconsistent or silent, and how each was settled.

## A. Item by item

### Section 1: research questions and hypotheses

| Plan | Implementation | Status |
|---|---|---|
| RQ1, H1a to H1c: both models against the three baselines, six paired bootstrap intervals of PR AUC, no correction, no pooled verdict | `evaluate.h1_comparisons`; all six passed | Match |
| RQ2, H2: 0.05 margin, ordered verdicts | `evaluate.h2_rule`, `h2_verdict`; "xgboost better" | Match |
| RQ3, H3: ROC AUC on 5year against 1year, independent stratified bootstraps; PR AUC over prevalence supporting | `evaluate.h3_test`; passed for the MLP, failed for XGBoost | Match |
| Rules, margins, seed 42 and Platt fixed by Gate 1 and not altered after the test run | Committed 19 Nov (6848d5f), after Gate 1 (15 Nov) but before any predictions existed; unchanged since | Changed (date) |

### Section 2: deliverables

| Plan | Implementation | Status |
|---|---|---|
| Two models, one deep learning in PyTorch | XGBoost and a PyTorch MLP | Match |
| Borrowed code referenced in comments | Reference comments on the Z' coefficients (Altman, 1983), fast DeLong (Sun and Xu, 2014), Platt (1999) and XGBoost (Chen and Guestrin, 2016) | Match |
| Report, front page, effort table, GenAI listed | Not in the repository | Outside the repository |

### Section 3: dataset

| Plan | Implementation | Status |
|---|---|---|
| Five UCI files from the zip, checked against published counts | `load.py`, `config.yaml` raw_counts, `tests/test_raw_counts.py` | Match |
| Exact duplicates removed before the split, count logged; class weight computed, not typed | 60 to 90 removed per file; class weight 13.36 for 5year computed in code | Match |
| Files never pooled; no firm identifiers | Each file split, tuned and scored on its own | Match |

### Section 4: method

| Plan | Implementation | Status |
|---|---|---|
| Stratified 80/20 split, seed 42, frozen | `split.py`, `data/splits/` | Match |
| 5-fold CV repeated 3 times; inner 15% split for early stopping; final refit at the median best iteration | `cv_folds`, `inner_split`; XGBoost 210 trees, MLP 84 epochs | Match |
| Bootstrap: 2,000 stratified resamples, shared indices, seed from config | `stratified_bootstrap_indices`, `config.yaml` bootstrap | Match |
| Preprocessing steps 1 to 5 (infinite to missing, indicators above 5%, median, winsorise 1/99, Spearman 0.95 filter keeping the less missing ratio, Altman inputs protected) | `preprocess.RatioPreprocessor` | Match |
| Step 6: logistic regressions standardised; MLP standardise or quantile transform "if skew remains; decided on CV evidence" | StandardScaler for both regressions; MLP quantile chosen on CV (0.663 against 0.592) | Match (rule settled 2 Dec) |
| Original Z' on pipeline output, −Z' as score | `baselines.oof_original_z` | Match |
| Refitted Z' and logistic: standardised, L2, balanced, C over 0.01 to 10 | C = 10 and C = 0.01 | Match |
| XGBoost: search space, 40 configurations, tuned class weighting, early stopping 50 rounds, median refit, 5 seeds | `xgb_model.py`; frozen configuration in the 1 Dec row | Match |
| MLP: BCEWithLogitsLoss, AdamW, tuned pos_weight, early stopping on inner split PR AUC, patience 20, 30 configurations, 5 seeds, search space as planned | `mlp_model.py`; frozen configuration in the MLP freeze row | Match |
| Platt for every scorer on concatenated OOF predictions of all three repeats; thresholds on the same OOF predictions | `calibrate.py`, `evaluate.oof_cost_thresholds` | Match |
| Seeds: headline, OOF, calibrators, thresholds and paired tests from seed 42; five seed mean and std of PR AUC as stability evidence | Seed 42 everywhere; stability as the out of fold spread over seeds 42 to 46 (training fit kept for reference) | Match (see B3) |
| Metrics: PR AUC; ROC AUC; Brier with reliability diagrams; recall and precision at 5% FPR; expected cost at ratios 5, 10, 20, 50; DeLong for ROC AUC | All computed on the test set. Reliability diagram drawn from cross fitted OOF probabilities, not from the test set | Match, except see B7 |
| SHAP on training data only, frozen models, compared with the Altman inputs | `explain.py`, run after the freeze | Match |
| E1: all five scorers on 5year | `run_test` | Match |
| E2: frozen configurations on all five files, own split, preprocessing refitted, rank metrics only; 5year reuses E1 | `xgb_model e2`, `mlp_model e2`, `run_test` | Match |
| E3: native missing handling and feature selection ablations | Cut on 30 Nov (first in the cut order) | Cut |
| Environment: Python 3.11, pinned requirements, laptop CPU | Python 3.11.15 on the nominated Mac; OpenMP setting needed (B6) | Match |

### Sections 5 and 6: roles and timeline

| Plan | Implementation | Status |
|---|---|---|
| Owners: Abdalla baselines, harness, SHAP, H3, test run; Cameron EDA, preprocessing, XGBoost, E2 XGBoost, E3, error analysis; Zack MLP, calibration, Figures 2 and 3, E2 MLP, stability summary | Owner lines in each module match. The MLP runner, the calibration command and the stability summary were finished on 2 Dec by Abdalla's finishing branch (commits authored as the module owners where the diff was only their module) | Match, with help on 2 Dec |
| Error analysis (Cameron) | Cut on 2 Dec | Cut |
| Gate 1 (15 Nov), Gate 2 (22 Nov), freeze (25 Nov), SHAP (25 to 26 Nov), test run (26 Nov), full draft (29 Nov) | Freeze, SHAP and test run on 2 Dec (timeline rows of 30 Nov and 2 Dec) | Changed (dates) |
| Submission Thu 3 Dec, clean rerun Wed 2 Dec | Clean rerun done Wed 2 Dec; a second one is planned Thu 3 Dec before the zip | Match |

### Section 7: ways of working

| Plan | Implementation | Status |
|---|---|---|
| Changes reach main through pull requests reviewed by Abdalla (or Cameron) | PRs 1 to 14 | Match |
| Branches owner/topic, small PRs | Mostly; the finishing work on 2 Dec went through one larger PR (#14) of 21 commits, one step per commit | Changed |
| Only `evaluate.py` reads the test indices | `tests/test_test_indices_guard.py` checks `src/` and `notebooks/` | Match |
| Test run procedure: freeze, tag `model_freeze`, one run from a clean environment at the tag, output committed unchanged with the hash logged, the other member confirms the hash | Done on 2 Dec (5207057, 10940b7); Cameron's confirmation of the hash is still to be recorded | Match, one step open |
| Task board, hours log, WhatsApp updates, meetings | Not in the repository | Outside the repository |

### Section 8: report plan (figures and appendix)

| Plan | Implementation | Status |
|---|---|---|
| Figure 1: class balance and missingness by ratio | `results/figures/figure1_class_balance_missingness.png` | Match |
| Figure 2: PR curves, five scorers, test set | `figure2_pr_curves_5year.png` | Match |
| Figure 3: expected cost against cost ratio, OOF thresholds | `figure3_expected_cost_5year.png` | Match |
| Figure 4: SHAP top 10, both models, against the Altman inputs | `figure4_shap_drivers_5year.png` | Match |
| Appendix: the five Altman inputs by class after winsorising | `appendix_altman_by_class_5year.png` (2 Dec) | Match |
| Appendix: MLP training and validation curves | `appendix_mlp_training_curves_5year.png` (2 Dec) | Match |
| EDA notebook (plan Section 11): class balance, missingness, infinite values, distributions, correlation heatmap, Altman inputs by class; skew figures for the MLP scaler choice | All in `01_eda.ipynb`; distributions shown as skew before and after winsorising; heatmap and Altman figures added 2 Dec | Match |
| Appendix: reliability diagrams for all five scorers | `reliability_5year.png` (OOF, cross fitted) | Match (see B7) |
| Appendix: E2 horizon table, five seed stability table, search grids and metric tables | `REPORT_NUMBERS.md`, `results_tables.json`, `*_search.json`, `*_cv.json` | Match |

### Sections 9 and 10: risks and Gate 1 actions

| Plan | Implementation | Status |
|---|---|---|
| Leakage controls: transforms inside folds, SHAP on training data, one test run, 5year not scored twice | All in place and tested | Match |
| Early stopping leakage: inner split of the training fold | Both models (see B5 for one difference) | Match |
| Reading notes, Blackboard access check | Not in the repository | Outside the repository |

## B. Where the plan was wrong, inconsistent or silent

1. **OOF predictions and the seed 42 model (plan Section 13, conflict 1).**
   The plan says the OOF predictions use the seed 42 model, but OOF
   predictions come from the cross validation models, never from the final
   model. Settled: the CV runs of the final configuration use seed 42
   (decision log, 19 Nov seed row).

2. **"PR AUC" was not defined.** Area under the interpolated PR curve and
   average precision differ, and interpolation can overstate the area.
   Settled: average precision throughout (19 Nov, OOF format row).

3. **Five seed stability: which data?** The plan asks for the five seed mean
   and standard deviation of PR AUC but says neither on which rows nor how
   it fits with scoring the test set once with seed 42 models only. First
   settled as training rows (2 Dec), where XGBoost reaches 0.999 for every
   seed, which shows only the fit. Then measured out of fold, on the same
   15 folds with only the model seed changing: XGBoost 0.7534 ± 0.0017, MLP
   0.6604 ± 0.0028. The report uses the out of fold figures.

4. **The H2 margin was justified by an interval width nobody could know yet
   (conflict 3).** The plan expected the interval of a PR AUC difference to
   span about ±0.05. On the test set the H2 interval's half width is 0.057
   and the H1 ones are 0.083 to 0.091, so the estimate was about right for
   H2 and too narrow for the model against baseline comparisons. The margin
   was not changed.

5. **Early stopping and the preprocessor (silent).** The plan says only that
   early stopping uses an inner split of the training fold. XGBoost fits its
   preprocessor on all fitting rows of a fold (including the stopping rows);
   the MLP fits its preprocessor and scaler without them. Neither uses the
   scored fold or test data and the preprocessor never sees labels, so there
   is no leakage, but the two models are not set up identically and the
   report should say so.

6. **Environment and machine (silent).** The plan assumed the pinned
   requirements would run anywhere and named one machine for the freeze. On
   macOS torch and xgboost load two OpenMP runtimes, and any process holding
   both hangs or crashes unless `OMP_NUM_THREADS=1`. And the XGBoost search
   ran on a team member's Windows machine in an Anaconda environment, not
   the pinned one: rerun on the nominated Mac it ranks the same top three in
   a different order (configuration 38 by 0.0001 over the frozen 12). The
   frozen choice stands and is disclosed (decision log, 2 Dec).

7. **Reliability diagrams: OOF or test? (silent).** The plan lists "Brier
   score with reliability diagrams" among the metrics without saying on
   which predictions the diagrams are drawn. The test Brier score is
   reported; the reliability diagram uses cross fitted OOF probabilities.
   A test set diagram would rest on 82 bankruptcies, about 8 per bin on
   average, too few to read.

8. **Original Z' on pipeline output (conflict 2).** Computing the published
   Z' on imputed, winsorised ratios means it is not exactly Altman's score for
   extreme or incomplete firms and his zones hold only approximately. Kept as
   planned; the report must state it.

9. **MLP scaler choice (Section 4, step 6).** "If skew remains; decided on CV
   evidence" did not say when or on which configuration. Settled on 2 Dec,
   before the comparison: the search winner, both scalers, same folds,
   higher mean OOF PR AUC kept. The search ran with StandardScaler, so the
   quantile scaler was never tried on other configurations.

10. **H3 labelling (conflict 4) and the horizon trend.** 2year to 4year are
    labelled "Horizon experiment (H3)" but only 5year against 1year is
    tested. The E2 ROC AUC trend turned out not to be monotonic (XGBoost
    0.964, 0.960, 0.967, 0.940, 0.952 from 1 to 5 years), which supports
    describing rather than testing it.

11. **Repository layout.** The plan's layout lists eight modules. The build
    added `calibrate.py`, `figures.py` (Zack), `eda.py` (Cameron) and
    `results.py` (Abdalla), so that no logic lives only in a notebook, as the
    plan's own code standards require.

12. **Schedule.** Gate 2 and the 25 Nov freeze were missed by a week; the
    preprocessing pipeline (planned 17 Nov) merged on 27 Nov and XGBoost on
    1 Dec. The hypothesis rules were fixed on 19 Nov, before any predictions
    existed, so the delay did not touch them. The report should state the
    dates.

13. **The H3 supporting measure depends on prevalence (plan Sections 1 and
    4).** PR AUC divided by the bankrupt share can reach 1 / share, 14.3 on
    5year and 25.7 on 1year, so it is larger on 1year at equal ranking
    quality. It points the opposite way to ROC AUC, raw PR AUC and the
    normalised PR AUC, (PR AUC − share) / (1 − share), all of which favour
    5year. The normalised value is now reported next to it; the H3 rule (ROC
    AUC) is unchanged.

14. **Report structure and cover page against the brief.** The brief
    recommends a results and discussion subsection in each model section
    (6.3) and marks results and discussion (5) separately from the
    comparison across models (5); the plan puts all results in Section 8.
    The brief's cover page also asks for the convenor's name and each
    member's name and student number, which the plan's front page list
    omits. Both are settled in the decision log (2 Dec).

15. **Process slip on 2 Dec.** Commit 6d6002d, a decision log commit, also
    carried the first drafts of `02_models.ipynb` and `03_results.ipynb`
    (picked up by `git commit -a`). It was left as is, because rewriting it
    would change hashes already in the decision log.

## C. Still open before submission

- Cameron confirms the test run commit hash (10940b7) in the decision log.
- The Thu 3 Dec morning clean rerun of `03_results.ipynb`.
- Report, signed effort table (brief template; unsigned means 0 for that
  member), cover page as the brief lists it, references checked against
  DOIs.
- Build the zip with `scripts/make_submission.sh report.pdf` from a clean
  tree.
