"""Shared evaluation harness that every scorer passes through.

Out of fold predictions are checked against the shared folds from cv_folds,
saved, loaded and summarised as cross validation metrics. The cost thresholds
are chosen on the same out of fold predictions, after Platt calibration.

The hypothesis tests follow the fixed rows in docs/decision_log.md: a
stratified bootstrap whose resample indices are shared by every scorer on a
file, percentile intervals, the six H1a to H1c comparisons, the H2 verdict,
the H3 horizon test and the DeLong test for ROC AUC.

This is the only module that may read the test indices. run_test scores the
test set once, after the model freeze, and refuses to run again once
results/test/ holds output. Every other function here is pure or reads
training data only.

Prediction format: one DataFrame per file and scorer, with one row per scored
row in each of the 15 folds (so each training row appears once per repeat),
and these columns:

    row_id  row_id of the statement, as in load_training_set
    label   class label, 1 = bankrupt
    scorer  one of SCORERS, the same on every row
    repeat  cross validation repeat from cv_folds, from 0
    fold    fold within the repeat from cv_folds, from 0
    score   uncalibrated risk score, higher meaning more likely bankrupt
            (for original Z' this is -Z')

Test predictions, one CSV per file, have the columns row_id, label, scorer,
score (as above) and probability, the Platt calibrated probability of
bankruptcy (empty for the E2 files, which get rank metrics only).

Owner: Abdalla
"""

import json
import math
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any, Protocol

import joblib
import numpy as np
import pandas as pd
from scipy.stats import norm, rankdata
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    precision_score,
    roc_auc_score,
    roc_curve,
)

from src.config import REPO_ROOT, load_config
from src.figures import expected_cost
from src.load import FEATURES, LABEL, load_file
from src.split import ROW_ID, cv_folds, load_training_set

SCORERS: tuple[str, ...] = (
    "original_z",
    "refitted_z",
    "logistic",
    "xgboost",
    "mlp",
)
PREDICTION_COLUMNS: list[str] = ["row_id", "label", "scorer", "repeat", "fold", "score"]
TEST_PREDICTION_COLUMNS: list[str] = [
    "row_id",
    "label",
    "scorer",
    "score",
    "probability",
]
FOLD_METRICS: list[str] = ["pr_auc", "roc_auc", "pr_auc_over_share"]

# The two models and the hypothesis each comparator answers (decision log).
MODELS: tuple[str, ...] = ("xgboost", "mlp")
H1_COMPARATORS: dict[str, str] = {
    "original_z": "H1a",
    "refitted_z": "H1b",
    "logistic": "H1c",
}
H2_MARGIN: float = 0.05
H2_PASSING_VERDICTS: tuple[str, ...] = ("xgboost better", "xgboost matches")
# The operating point for recall and precision (plan Section 4, Metrics).
FALSE_POSITIVE_RATE: float = 0.05
# E1 and the H3 decision use these files; the other files are described only.
MAIN_STEM: str = "5year"
H3_STEM: str = "1year"

Metric = Callable[[np.ndarray, np.ndarray], float]


class Scorer(Protocol):
    """A frozen model, such as FittedBaseline or FittedMLP."""

    def score(self, x: pd.DataFrame) -> np.ndarray:
        """Return one uncalibrated risk score per row of raw ratios."""


def validate_oof_predictions(
    predictions: pd.DataFrame, stem: str, config: dict[str, Any] | None = None
) -> None:
    """Check that out of fold predictions follow the prediction format.

    Every fold must hold exactly the rows cv_folds scores in it, so the
    predictions of all five scorers are paired row by row.

    Args:
        predictions: Out of fold predictions of one scorer on one file, in
            the prediction format described in the module docstring.
        stem: File name without extension, e.g. 5year.
        config: Parsed project configuration. Read from config.yaml if None.

    Raises:
        ValueError: If the columns differ from PREDICTION_COLUMNS, the frame
            does not hold exactly one scorer from SCORERS, a score is not
            finite, a fold's row_ids differ from those cv_folds scores in it,
            a label differs from load_training_set, or a row lies outside the
            folds from cv_folds.
    """
    if config is None:
        config = load_config()
    if list(predictions.columns) != PREDICTION_COLUMNS:
        raise ValueError(
            f"{stem}: expected columns {PREDICTION_COLUMNS}, "
            f"found {list(predictions.columns)}"
        )

    scorers = predictions["scorer"].unique()
    if len(scorers) != 1:
        raise ValueError(f"{stem}: expected one scorer per frame, found {scorers}")
    scorer = scorers[0]
    if scorer not in SCORERS:
        raise ValueError(
            f"{stem}: unknown scorer {scorer!r}, expected one of {SCORERS}"
        )

    if not np.isfinite(predictions["score"].to_numpy(dtype=float)).all():
        raise ValueError(f"{stem} {scorer}: every score must be finite")

    training = load_training_set(stem, config)
    folds = cv_folds(stem, config)
    for repeat, fold, _, score_row_ids in folds:
        part = predictions[
            (predictions["repeat"] == repeat) & (predictions["fold"] == fold)
        ]
        if not pd.Index(part["row_id"]).sort_values().equals(score_row_ids):
            raise ValueError(
                f"{stem} {scorer}: repeat {repeat} fold {fold} must hold exactly "
                "the rows cv_folds scores in that fold"
            )
        expected = training.loc[part["row_id"], LABEL].to_numpy()
        if not np.array_equal(part["label"].to_numpy(), expected):
            raise ValueError(
                f"{stem} {scorer}: repeat {repeat} fold {fold} has a label that "
                "differs from load_training_set"
            )

    # Every fold matched above, so any further rows lie outside the folds.
    if len(predictions) != sum(len(score) for _, _, _, score in folds):
        raise ValueError(f"{stem} {scorer}: rows found outside the cv_folds folds")


def oof_predictions_path(stem: str, scorer: str, config: dict[str, Any]) -> Path:
    """Locate the out of fold predictions file of one file and scorer.

    Args:
        stem: File name without extension, e.g. 5year.
        scorer: One of SCORERS.
        config: Parsed project configuration.

    Returns:
        The path of the CSV holding the predictions.
    """
    pattern = config["paths"]["oof_predictions_pattern"]
    return REPO_ROOT / pattern.format(stem=stem, scorer=scorer)


def save_oof_predictions(
    predictions: pd.DataFrame, stem: str, config: dict[str, Any] | None = None
) -> Path:
    """Validate out of fold predictions and write them to their CSV.

    An existing file is overwritten, because predictions are regenerated
    while a scorer is tuned.

    Args:
        predictions: Out of fold predictions of one scorer on one file, in
            the prediction format.
        stem: File name without extension, e.g. 5year.
        config: Parsed project configuration. Read from config.yaml if None.

    Returns:
        The file written.

    Raises:
        ValueError: If the predictions fail validate_oof_predictions.
    """
    if config is None:
        config = load_config()
    validate_oof_predictions(predictions, stem, config)
    path = oof_predictions_path(stem, predictions["scorer"].iloc[0], config)
    path.parent.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(path, index=False)
    return path


def load_oof_predictions(
    stem: str, scorer: str, config: dict[str, Any] | None = None
) -> pd.DataFrame:
    """Read the saved out of fold predictions of one file and scorer.

    Args:
        stem: File name without extension, e.g. 5year.
        scorer: One of SCORERS.
        config: Parsed project configuration. Read from config.yaml if None.

    Returns:
        The predictions in the prediction format, validated.

    Raises:
        ValueError: If the file fails validate_oof_predictions or holds a
            different scorer.
    """
    if config is None:
        config = load_config()
    predictions = pd.read_csv(oof_predictions_path(stem, scorer, config))
    validate_oof_predictions(predictions, stem, config)
    if predictions["scorer"].iloc[0] != scorer:
        raise ValueError(f"{stem}: file for {scorer} holds another scorer")
    return predictions


def cv_metrics(predictions: pd.DataFrame) -> dict[str, Any]:
    """Compute the rank metrics of each fold and their mean and spread.

    PR AUC is average precision (sklearn average_precision_score), which
    sums precision over each step in recall rather than interpolating
    between points, so it does not overstate the area. Dividing it by the
    fold's bankrupt share gives how many times better it is than a random
    ranking, which can be compared across files of different prevalence.

    Args:
        predictions: Validated out of fold predictions of one scorer, in the
            prediction format.

    Returns:
        A JSON ready dictionary with the scorer name; folds, one entry per
        (repeat, fold) in order with its pr_auc, roc_auc, bankrupt_share and
        pr_auc_over_share; and mean and std, the mean and sample standard
        deviation of pr_auc, roc_auc and pr_auc_over_share over the folds.
    """
    folds = []
    for (repeat, fold), part in predictions.groupby(["repeat", "fold"]):
        pr_auc = average_precision_score(part["label"], part["score"])
        share = part["label"].mean()
        folds.append(
            {
                "repeat": int(repeat),
                "fold": int(fold),
                "pr_auc": float(pr_auc),
                "roc_auc": float(roc_auc_score(part["label"], part["score"])),
                "bankrupt_share": float(share),
                "pr_auc_over_share": float(pr_auc / share),
            }
        )

    table = pd.DataFrame(folds)[FOLD_METRICS]
    return {
        "scorer": str(predictions["scorer"].iloc[0]),
        "folds": folds,
        "mean": table.mean().to_dict(),
        "std": table.std(ddof=1).to_dict(),
    }


def write_metrics_json(
    metrics: dict[str, Any], name: str, config: dict[str, Any] | None = None
) -> Path:
    """Write a metrics dictionary to a JSON file in the metrics folder.

    Keys are sorted and indented so that reruns give identical files and
    diffs stay readable. An existing file of the same name is overwritten.

    Args:
        metrics: JSON ready dictionary, e.g. from cv_metrics.
        name: File name without extension, e.g. 5year_logistic_cv.
        config: Parsed project configuration. Read from config.yaml if None.

    Returns:
        The file written.
    """
    if config is None:
        config = load_config()
    path = REPO_ROOT / config["paths"]["metrics_dir"] / f"{name}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(metrics, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return path


def cost_thresholds(
    probabilities: np.ndarray | pd.Series,
    labels: np.ndarray | pd.Series,
    cost_ratios: list[float],
) -> dict[float, float]:
    """Choose the threshold that minimises expected cost at each cost ratio.

    The candidates are every distinct probability, at which the statements
    with that probability or higher are flagged, plus one value just above
    the highest probability, which flags no statement. Expected cost comes
    from expected_cost in figures.py. On a tie the higher threshold is taken,
    so fewer statements are flagged.

    Args:
        probabilities: Calibrated out of fold probabilities of bankruptcy.
        labels: Class labels, 1 = bankrupt.
        cost_ratios: Cost of a missed bankruptcy relative to a false alarm,
            normally cost_ratios in config.yaml.

    Returns:
        The chosen threshold for each cost ratio, keyed by ratio.
    """
    probabilities = np.asarray(probabilities, dtype=float)
    labels = np.asarray(labels)
    candidates = np.unique(probabilities)
    candidates = np.append(candidates, np.nextafter(candidates[-1], np.inf))

    thresholds = {}
    for ratio in cost_ratios:
        costs = np.array(
            [expected_cost(labels, probabilities, t, ratio) for t in candidates]
        )
        # Candidates are ascending, so the last lowest cost is the higher
        # threshold on a tie.
        best = np.flatnonzero(costs == costs.min())[-1]
        thresholds[ratio] = float(candidates[best])
    return thresholds


def thresholds_path(stem: str, scorer: str, config: dict[str, Any]) -> Path:
    """Locate the saved cost thresholds of one file and scorer.

    Args:
        stem: File name without extension, e.g. 5year.
        scorer: One of SCORERS.
        config: Parsed project configuration.

    Returns:
        {stem}_{scorer}_thresholds.json in the folder holding the calibrators.
    """
    # calibrate.py imports this module, so it cannot be imported at the top.
    from src.calibrate import calibrator_path

    folder = calibrator_path(stem, scorer, config).parent
    return folder / f"{stem}_{scorer}_thresholds.json"


def oof_cost_thresholds(
    stem: str, scorer: str, config: dict[str, Any] | None = None
) -> dict[float, float]:
    """Choose and save one scorer's cost thresholds from its out of fold scores.

    The scorer's saved Platt calibrator turns its saved out of fold scores,
    from all three repeats, into probabilities, and cost_thresholds picks a
    threshold for each ratio in cost_ratios. No test data is read.

    Args:
        stem: File name without extension, e.g. 5year.
        scorer: One of SCORERS.
        config: Parsed project configuration. Read from config.yaml if None.

    Returns:
        The chosen threshold for each cost ratio, as written to
        thresholds_path.
    """
    # calibrate.py imports this module, so it cannot be imported at the top.
    from src.calibrate import load_calibrator

    if config is None:
        config = load_config()
    predictions = load_oof_predictions(stem, scorer, config)
    calibrator = load_calibrator(stem, scorer, config)
    thresholds = cost_thresholds(
        calibrator.predict(predictions["score"]),
        predictions["label"],
        config["cost_ratios"],
    )
    path = thresholds_path(stem, scorer, config)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps({str(ratio): t for ratio, t in thresholds.items()}, indent=2) + "\n",
        encoding="utf-8",
    )
    return thresholds


def load_thresholds(
    stem: str, scorer: str, config: dict[str, Any]
) -> dict[float, float]:
    """Read the saved cost thresholds of one file and scorer.

    Args:
        stem: File name without extension, e.g. 5year.
        scorer: One of SCORERS.
        config: Parsed project configuration, for cost_ratios.

    Returns:
        The threshold for each ratio in cost_ratios, keyed by ratio.

    Raises:
        ValueError: If the file lacks a threshold for one of the ratios.
    """
    path = thresholds_path(stem, scorer, config)
    saved = json.loads(path.read_text(encoding="utf-8"))
    missing = [ratio for ratio in config["cost_ratios"] if str(ratio) not in saved]
    if missing:
        raise ValueError(f"{path.name} has no threshold for cost ratios {missing}")
    return {ratio: float(saved[str(ratio)]) for ratio in config["cost_ratios"]}


def stratified_bootstrap_indices(
    labels: np.ndarray | pd.Series,
    n_resamples: int,
    seed: int | np.random.SeedSequence,
) -> np.ndarray:
    """Draw bootstrap resamples that keep the number of each class.

    Bankrupt and non bankrupt rows are resampled separately with replacement,
    so every resample holds as many of each as the original. Every scorer on
    a file is scored on the same resamples, which pairs their differences.

    Args:
        labels: Class labels, 1 = bankrupt.
        n_resamples: Number of resamples, normally bootstrap.n_resamples in
            config.yaml.
        seed: Seed of the random generator, normally bootstrap.seed.

    Returns:
        An array of shape (n_resamples, n_rows) of row positions into labels,
        the bankrupt rows first in each resample.
    """
    labels = np.asarray(labels)
    rng = np.random.default_rng(seed)
    classes = [np.flatnonzero(labels == value) for value in (1, 0)]
    return np.hstack(
        [
            rng.choice(rows, size=(n_resamples, len(rows)), replace=True)
            for rows in classes
        ]
    )


def bootstrap_metric(
    labels: np.ndarray | pd.Series,
    scores: np.ndarray | pd.Series,
    indices: np.ndarray,
    metric: Metric,
) -> np.ndarray:
    """Compute a metric on each bootstrap resample.

    Args:
        labels: Class labels, 1 = bankrupt.
        scores: Risk scores, one per label.
        indices: Resamples from stratified_bootstrap_indices.
        metric: Takes labels and scores, e.g. average_precision_score.

    Returns:
        One value per resample.
    """
    labels = np.asarray(labels)
    scores = np.asarray(scores, dtype=float)
    return np.array([metric(labels[rows], scores[rows]) for rows in indices])


def percentile_interval(differences: np.ndarray) -> tuple[float, float]:
    """Give the 95% percentile interval of bootstrapped differences.

    Args:
        differences: One difference per resample.

    Returns:
        The 2.5th and 97.5th percentiles.
    """
    low, high = np.percentile(differences, [2.5, 97.5])
    return float(low), float(high)


def h1_comparisons(
    labels: np.ndarray | pd.Series,
    scores_by_scorer: Mapping[str, np.ndarray | pd.Series],
    indices: np.ndarray,
) -> dict[str, dict[str, Any]]:
    """Run the six H1a to H1c comparisons of test PR AUC.

    Each of xgboost and mlp is compared with original_z (H1a), refitted_z
    (H1b) and logistic (H1c). PR AUC is average precision. Each comparison
    passes if the 95% percentile interval of the paired difference (model
    minus comparator) lies entirely above zero. There is no pooled verdict
    and no multiple comparison correction.

    Args:
        labels: Test labels, 1 = bankrupt.
        scores_by_scorer: Uncalibrated test scores of each scorer in SCORERS.
        indices: Resamples from stratified_bootstrap_indices, shared by
            every scorer.

    Returns:
        For each comparison, keyed {model}_minus_{comparator}: the
        hypothesis, model, comparator, point difference, low and high ends
        of the interval, and passed.
    """
    resampled = {
        scorer: bootstrap_metric(labels, scores, indices, average_precision_score)
        for scorer, scores in scores_by_scorer.items()
    }
    point = {
        scorer: average_precision_score(labels, scores)
        for scorer, scores in scores_by_scorer.items()
    }
    comparisons = {}
    for model in MODELS:
        for comparator, hypothesis in H1_COMPARATORS.items():
            low, high = percentile_interval(resampled[model] - resampled[comparator])
            comparisons[f"{model}_minus_{comparator}"] = {
                "hypothesis": hypothesis,
                "model": model,
                "comparator": comparator,
                "difference": float(point[model] - point[comparator]),
                "low": low,
                "high": high,
                "passed": low > 0,
            }
    return comparisons


def h2_rule(low: float, high: float, margin: float = H2_MARGIN) -> str:
    """Turn the interval of xgboost minus mlp PR AUC into the H2 verdict.

    The verdicts are checked in the order fixed in the decision log.

    Args:
        low: Lower end of the 95% interval.
        high: Upper end of the 95% interval.
        margin: How far below zero the lower end may lie for a match.

    Returns:
        "xgboost better", "mlp better", "xgboost matches" or "inconclusive".
    """
    if low > 0:
        return "xgboost better"
    if high < 0:
        return "mlp better"
    if low > -margin:
        return "xgboost matches"
    return "inconclusive"


def h2_verdict(
    labels: np.ndarray | pd.Series,
    xgb_scores: np.ndarray | pd.Series,
    mlp_scores: np.ndarray | pd.Series,
    indices: np.ndarray,
    margin: float = H2_MARGIN,
) -> dict[str, Any]:
    """Decide H2: XGBoost matches or beats the MLP on test PR AUC.

    Args:
        labels: Test labels, 1 = bankrupt.
        xgb_scores: Uncalibrated XGBoost test scores.
        mlp_scores: Uncalibrated MLP test scores.
        indices: Resamples from stratified_bootstrap_indices, the same as
            for H1.
        margin: The H2 margin, 0.05 PR AUC.

    Returns:
        The point difference (xgboost minus mlp), low and high ends of the
        95% percentile interval, margin, verdict from h2_rule, and passed,
        which is true for "xgboost better" and "xgboost matches".
    """
    differences = bootstrap_metric(
        labels, xgb_scores, indices, average_precision_score
    ) - bootstrap_metric(labels, mlp_scores, indices, average_precision_score)
    low, high = percentile_interval(differences)
    verdict = h2_rule(low, high, margin)
    return {
        "difference": float(
            average_precision_score(labels, xgb_scores)
            - average_precision_score(labels, mlp_scores)
        ),
        "low": low,
        "high": high,
        "margin": margin,
        "verdict": verdict,
        "passed": verdict in H2_PASSING_VERDICTS,
    }


def rank_metrics(
    labels: np.ndarray | pd.Series, scores: np.ndarray | pd.Series
) -> dict[str, float]:
    """Compute PR AUC, ROC AUC and PR AUC divided by the bankrupt share.

    Args:
        labels: Class labels, 1 = bankrupt.
        scores: Uncalibrated risk scores.

    Returns:
        pr_auc (average precision), roc_auc, bankrupt_share and
        pr_auc_over_share, as in cv_metrics.
    """
    pr_auc = float(average_precision_score(labels, scores))
    share = float(np.mean(labels))
    return {
        "pr_auc": pr_auc,
        "roc_auc": float(roc_auc_score(labels, scores)),
        "bankrupt_share": share,
        "pr_auc_over_share": pr_auc / share,
    }


def h3_test(
    labels_5year: np.ndarray | pd.Series,
    scores_5year: np.ndarray | pd.Series,
    labels_1year: np.ndarray | pd.Series,
    scores_1year: np.ndarray | pd.Series,
    seed: int,
    n_resamples: int,
) -> dict[str, Any]:
    """Test H3 for one model: higher ROC AUC on 5year than on 1year.

    The two test sets hold different statements, so they get independent
    stratified bootstraps. The 5year resamples come from the seed itself,
    the same ones H1 and H2 use; the 1year resamples come from a child
    seed spawned from it, so the two streams are independent. H3 passes if
    the 95% percentile interval of (5year minus 1year) lies above zero.

    Args:
        labels_5year: Test labels of 5year.arff.
        scores_5year: The model's uncalibrated test scores on 5year.arff.
        labels_1year: Test labels of 1year.arff.
        scores_1year: The model's uncalibrated test scores on 1year.arff.
        seed: Bootstrap seed, normally bootstrap.seed in config.yaml.
        n_resamples: Resamples per file, normally bootstrap.n_resamples.

    Returns:
        ROC AUC on each file, the point difference, low and high ends of the
        interval, passed, and the supporting PR AUC divided by the test
        bankrupt share on each file.
    """
    indices_5year = stratified_bootstrap_indices(labels_5year, n_resamples, seed)
    child = np.random.SeedSequence(seed).spawn(1)[0]
    indices_1year = stratified_bootstrap_indices(labels_1year, n_resamples, child)
    differences = bootstrap_metric(
        labels_5year, scores_5year, indices_5year, roc_auc_score
    ) - bootstrap_metric(labels_1year, scores_1year, indices_1year, roc_auc_score)
    low, high = percentile_interval(differences)

    metrics_5year = rank_metrics(labels_5year, scores_5year)
    metrics_1year = rank_metrics(labels_1year, scores_1year)
    return {
        "roc_auc_5year": metrics_5year["roc_auc"],
        "roc_auc_1year": metrics_1year["roc_auc"],
        "difference": metrics_5year["roc_auc"] - metrics_1year["roc_auc"],
        "low": low,
        "high": high,
        "passed": low > 0,
        "pr_auc_over_share_5year": metrics_5year["pr_auc_over_share"],
        "pr_auc_over_share_1year": metrics_1year["pr_auc_over_share"],
    }


# Fast DeLong algorithm of Sun, X. and Xu, W. (2014), Fast implementation of
# DeLong's algorithm for comparing the areas under correlated receiver
# operating characteristic curves, IEEE Signal Processing Letters, 21(11),
# 1389 to 1393, which computes the structural components of DeLong, E. R.,
# DeLong, D. M. and Clarke-Pearson, D. L. (1988), Biometrics, 44(3), 837 to
# 845, from midranks instead of comparing every pair of rows.
def delong_covariance(
    labels: np.ndarray | pd.Series, scores: list[np.ndarray | pd.Series]
) -> tuple[np.ndarray, np.ndarray]:
    """Compute the ROC AUCs of correlated scorers and their DeLong covariance.

    Args:
        labels: Class labels, 1 = bankrupt.
        scores: Risk scores of each scorer on the same rows.

    Returns:
        The ROC AUC of each scorer, and their covariance matrix.
    """
    positive = np.asarray(labels) == 1
    m, n = int(positive.sum()), int((~positive).sum())
    aucs, positive_parts, negative_parts = [], [], []
    for values in scores:
        values = np.asarray(values, dtype=float)
        x, y = values[positive], values[~positive]
        # Midranks: tied values share the mean of their ranks.
        combined = rankdata(np.concatenate([x, y]))
        within_x, within_y = rankdata(x), rankdata(y)
        aucs.append((combined[:m].sum() / m - (m + 1) / 2) / n)
        # Share of negatives ranked below each positive, and of positives
        # ranked above each negative.
        positive_parts.append((combined[:m] - within_x) / n)
        negative_parts.append(1 - (combined[m:] - within_y) / m)
    covariance = (
        np.atleast_2d(np.cov(positive_parts)) / m
        + np.atleast_2d(np.cov(negative_parts)) / n
    )
    return np.array(aucs), covariance


def delong_test(
    labels: np.ndarray | pd.Series,
    scores_a: np.ndarray | pd.Series,
    scores_b: np.ndarray | pd.Series,
) -> tuple[float, float]:
    """Test whether two correlated ROC AUCs on the same rows differ.

    Args:
        labels: Class labels, 1 = bankrupt.
        scores_a: Risk scores of the first scorer.
        scores_b: Risk scores of the second scorer, on the same rows.

    Returns:
        The z statistic of ROC AUC a minus ROC AUC b, and its two sided
        p value. Two scorers that rank every pair of rows the same way give
        z = 0 and p = 1.
    """
    aucs, covariance = delong_covariance(labels, [scores_a, scores_b])
    difference = aucs[0] - aucs[1]
    variance = covariance[0, 0] + covariance[1, 1] - 2 * covariance[0, 1]
    if variance <= 0:
        if difference == 0:
            return 0.0, 1.0
        return math.copysign(math.inf, difference), 0.0
    z = difference / math.sqrt(variance)
    return float(z), float(2 * norm.sf(abs(z)))


def at_false_positive_rate(
    labels: np.ndarray | pd.Series,
    scores: np.ndarray | pd.Series,
    rate: float = FALSE_POSITIVE_RATE,
) -> tuple[float, float]:
    """Read recall and precision off the ROC curve at a false positive rate.

    The operating point is the lowest score threshold whose false positive
    rate does not exceed rate. It describes the curve being scored, like ROC
    AUC, and is not a threshold for decisions; those come from
    cost_thresholds on out of fold predictions.

    Args:
        labels: Class labels, 1 = bankrupt.
        scores: Risk scores.
        rate: The highest false positive rate allowed.

    Returns:
        Recall and precision at that threshold; precision is 0 if no row is
        flagged.
    """
    false_positive_rate, recall, thresholds = roc_curve(
        labels, scores, drop_intermediate=False
    )
    point = np.flatnonzero(false_positive_rate <= rate)[-1]
    flagged = np.asarray(scores) >= thresholds[point]
    precision = precision_score(labels, flagged, zero_division=0)
    return float(recall[point]), float(precision)


def score_rows(model: Scorer, frame: pd.DataFrame) -> np.ndarray:
    """Score rows of raw ratios with a frozen model.

    Args:
        model: Any object with .score(raw ratios).
        frame: Rows holding the FEATURES columns.

    Returns:
        One uncalibrated risk score per row.

    Raises:
        ValueError: If a score is not finite.
    """
    scores = np.asarray(model.score(frame[FEATURES]), dtype=float)
    if not np.isfinite(scores).all():
        raise ValueError("every test score must be finite")
    return scores


def predict_test_rows(
    models: Mapping[str, Scorer],
    frame: pd.DataFrame,
    calibrators: Mapping[str, Any] | None = None,
) -> pd.DataFrame:
    """Score one file's test rows with every model, in the test format.

    Args:
        models: Frozen model of each scorer.
        frame: Test rows indexed by row_id, with FEATURES and the label.
        calibrators: PlattCalibrator of each scorer, or None for the E2
            files, whose probability column is then empty.

    Returns:
        One row per test row and scorer, in TEST_PREDICTION_COLUMNS.
    """
    parts = []
    for scorer, model in models.items():
        scores = score_rows(model, frame)
        probability = (
            calibrators[scorer].predict(scores) if calibrators is not None else np.nan
        )
        parts.append(
            pd.DataFrame(
                {
                    "row_id": frame.index.to_numpy(),
                    "label": frame[LABEL].to_numpy(),
                    "scorer": scorer,
                    "score": scores,
                    "probability": probability,
                }
            )
        )
    return pd.concat(parts, ignore_index=True)[TEST_PREDICTION_COLUMNS]


def score_test_set(
    models: Mapping[str, Scorer],
    calibrators: Mapping[str, Any],
    thresholds: Mapping[str, Mapping[float, float]],
    test_frame: pd.DataFrame,
    config: dict[str, Any],
) -> dict[str, Any]:
    """Compute every E1 test metric and hypothesis test from fitted objects.

    A pure function: it reads no file and fits nothing. PR AUC and ROC AUC
    use uncalibrated scores; the Brier score and expected cost use the
    calibrated probabilities. One set of bootstrap resamples is shared by
    H1 and H2.

    Args:
        models: Frozen model of each scorer in SCORERS, each with
            .score(raw ratios), as FittedBaseline and FittedMLP.
        calibrators: PlattCalibrator of each scorer.
        thresholds: Out of fold cost threshold of each scorer at each ratio
            in cost_ratios.
        test_frame: Test rows of 5year.arff indexed by row_id, with FEATURES
            and the label.
        config: Parsed project configuration, for bootstrap and cost_ratios.

    Returns:
        A JSON ready dictionary: n_rows and bankrupt; for each scorer its
        rank metrics, brier, recall_at_fpr and precision_at_fpr at
        FALSE_POSITIVE_RATE, and expected_cost at each ratio; h1 from
        h1_comparisons, h2 from h2_verdict and delong for each H1 pair and
        xgboost against mlp.

    Raises:
        ValueError: If a scorer in SCORERS lacks a model, calibrator or
            thresholds.
    """
    for name, objects in (
        ("model", models),
        ("calibrator", calibrators),
        ("thresholds", thresholds),
    ):
        missing = [scorer for scorer in SCORERS if scorer not in objects]
        if missing:
            raise ValueError(f"no {name} for {missing}")

    predictions = predict_test_rows(
        {scorer: models[scorer] for scorer in SCORERS}, test_frame, calibrators
    )
    by_scorer = {
        scorer: predictions[predictions["scorer"] == scorer] for scorer in SCORERS
    }
    labels = test_frame[LABEL].to_numpy()
    scores = {scorer: part["score"].to_numpy() for scorer, part in by_scorer.items()}

    per_scorer = {}
    for scorer, part in by_scorer.items():
        probabilities = part["probability"].to_numpy()
        recall, precision = at_false_positive_rate(labels, scores[scorer])
        per_scorer[scorer] = {
            **rank_metrics(labels, scores[scorer]),
            "brier": float(brier_score_loss(labels, probabilities)),
            "recall_at_fpr": recall,
            "precision_at_fpr": precision,
            "expected_cost": {
                ratio: expected_cost(
                    labels, probabilities, thresholds[scorer][ratio], ratio
                )
                for ratio in config["cost_ratios"]
            },
        }

    indices = stratified_bootstrap_indices(
        labels, config["bootstrap"]["n_resamples"], config["bootstrap"]["seed"]
    )
    pairs = [(model, comparator) for model in MODELS for comparator in H1_COMPARATORS]
    delong = {}
    for a, b in [*pairs, ("xgboost", "mlp")]:
        z, p = delong_test(labels, scores[a], scores[b])
        delong[f"{a}_vs_{b}"] = {"z": z, "p": p}
    return {
        "n_rows": len(labels),
        "bankrupt": int(labels.sum()),
        "false_positive_rate": FALSE_POSITIVE_RATE,
        "scorers": per_scorer,
        "h1": h1_comparisons(labels, scores, indices),
        "h2": h2_verdict(labels, scores["xgboost"], scores["mlp"], indices),
        "delong": delong,
    }


def frozen_test_indices_path(stem: str, config: dict[str, Any]) -> Path:
    """Locate the frozen test indices of one file.

    Args:
        stem: File name without extension, e.g. 5year.
        config: Parsed project configuration.

    Returns:
        The path of the CSV holding the test row_ids.
    """
    return REPO_ROOT / config["paths"]["test_indices_pattern"].format(stem=stem)


def load_test_set(stem: str, config: dict[str, Any]) -> pd.DataFrame:
    """Load the deduplicated test rows of one file. Only run_test calls this.

    Args:
        stem: File name without extension, e.g. 5year.
        config: Parsed project configuration.

    Returns:
        The test rows as returned by load_file, in row_id order.
    """
    row_ids = pd.read_csv(frozen_test_indices_path(stem, config))[ROW_ID]
    return load_file(stem, config).loc[row_ids]


def frozen_model_path(stem: str, scorer: str, config: dict[str, Any]) -> Path:
    """Locate the frozen seed 42 model of one file and scorer.

    Args:
        stem: File name without extension, e.g. 5year.
        scorer: One of SCORERS.
        config: Parsed project configuration.

    Returns:
        {stem}_{scorer}.joblib in paths.models_dir.
    """
    return REPO_ROOT / config["paths"]["models_dir"] / f"{stem}_{scorer}.joblib"


def seed_model_path(stem: str, scorer: str, seed: int, config: dict[str, Any]) -> Path:
    """Locate the final model of one file, scorer and seed.

    Args:
        stem: File name without extension, e.g. 5year.
        scorer: xgboost or mlp, the scorers trained on several seeds.
        seed: Seed the model was trained with.
        config: Parsed project configuration.

    Returns:
        frozen_model_path for the nominated seed, and
        {stem}_{scorer}_seed{seed}.joblib in paths.models_dir otherwise.
    """
    if seed == config["seeds"]["nominated"]:
        return frozen_model_path(stem, scorer, config)
    return (
        REPO_ROOT / config["paths"]["models_dir"] / f"{stem}_{scorer}_seed{seed}.joblib"
    )


def seed_stability(
    stem: str, scorer: str, config: dict[str, Any] | None = None
) -> dict[str, Any]:
    """Measure how much a model's fit varies with the seed, on training rows.

    Each final model of seeds.models scores the training rows of the file it
    was fitted on, and the rank metrics are summarised over the seeds. The
    test set is never read (decision log, 2 Dec): this is stability
    evidence only, and it measures the fit, not generalisation.

    Args:
        stem: File name without extension, e.g. 5year.
        scorer: xgboost or mlp.
        config: Parsed project configuration. Read from config.yaml if None.

    Returns:
        pr_auc and roc_auc for each seed, and their mean and sample standard
        deviation over the seeds. Also written to
        <stem>_<scorer>_stability.json.
    """
    if config is None:
        config = load_config()
    training = load_training_set(stem, config)
    per_seed = {}
    for seed in config["seeds"]["models"]:
        model = joblib.load(seed_model_path(stem, scorer, seed, config))
        metrics = rank_metrics(training[LABEL], model.score(training[FEATURES]))
        per_seed[str(seed)] = {
            "pr_auc": metrics["pr_auc"],
            "roc_auc": metrics["roc_auc"],
        }
    summary: dict[str, Any] = {
        "stem": stem,
        "scorer": scorer,
        "rows": "training",
        "n_rows": len(training),
        "per_seed": per_seed,
    }
    values = {
        metric: [entry[metric] for entry in per_seed.values()]
        for metric in ("pr_auc", "roc_auc")
    }
    summary["mean"] = {metric: float(np.mean(v)) for metric, v in values.items()}
    # Sample standard deviation, as in cv_metrics.
    summary["std"] = {metric: float(np.std(v, ddof=1)) for metric, v in values.items()}
    write_metrics_json(summary, f"{stem}_{scorer}_stability", config)
    return summary


def oof_seed_stability(
    stem: str,
    scorer: str,
    oof_for_seed: Callable[[int], pd.DataFrame],
    config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Measure how much a model's out of fold performance varies with its seed.

    The frozen configuration is run on the same 15 folds and inner splits
    once per seed in seeds.models; only the model's own seed changes. Each
    run is summarised by its mean PR AUC and ROC AUC over the folds. Uses
    training rows only, so the test set is never read.

    Args:
        stem: File name without extension, e.g. 5year.
        scorer: xgboost or mlp.
        oof_for_seed: Returns the out of fold predictions of the frozen
            configuration trained with the given seed.
        config: Parsed project configuration. Read from config.yaml if None.

    Returns:
        pr_auc and roc_auc for each seed, and their mean and sample standard
        deviation over the seeds. Also written to
        <stem>_<scorer>_oof_stability.json.
    """
    if config is None:
        config = load_config()
    per_seed = {}
    for seed in config["seeds"]["models"]:
        summary = cv_metrics(oof_for_seed(seed))
        per_seed[str(seed)] = {
            "pr_auc": summary["mean"]["pr_auc"],
            "roc_auc": summary["mean"]["roc_auc"],
        }
    values = {
        metric: [entry[metric] for entry in per_seed.values()]
        for metric in ("pr_auc", "roc_auc")
    }
    result: dict[str, Any] = {
        "stem": stem,
        "scorer": scorer,
        "rows": "out of fold (training rows, 15 folds)",
        "per_seed": per_seed,
        "mean": {metric: float(np.mean(v)) for metric, v in values.items()},
        # Sample standard deviation, as in cv_metrics.
        "std": {metric: float(np.std(v, ddof=1)) for metric, v in values.items()},
    }
    write_metrics_json(result, f"{stem}_{scorer}_oof_stability", config)
    return result


def run_output_dir(config: dict[str, Any]) -> Path:
    """Locate the folder of the single test run's output.

    Args:
        config: Parsed project configuration.

    Returns:
        results/test under the repository.
    """
    return REPO_ROOT / config["paths"]["results_dir"] / "test"


def run_test(config: dict[str, Any] | None = None) -> list[Path]:
    """Score the test sets once, after the model freeze.

    E1 scores all five frozen scorers on the 5year test set through
    score_test_set. E2 scores the frozen XGBoost and MLP on the test sets of
    the other four files, rank metrics only; for 5year, E2 reports the rank
    metrics of the same E1 models on the same rows. H3 compares each model's
    ROC AUC on 5year and 1year with h3_test. Every file is read and every
    metric computed before anything is written.

    Args:
        config: Parsed project configuration. Read from config.yaml if None.

    Returns:
        The files written: one test predictions CSV per file and
        metrics.json, all in results/test.

    Raises:
        FileExistsError: If results/test already holds output; the test set
            is scored once.
        FileNotFoundError: If any test indices, frozen model, calibrator or
            thresholds file is missing; every missing file is named.
    """
    # calibrate.py imports this module, so it cannot be imported at the top.
    from src.calibrate import calibrator_path, load_calibrator

    if config is None:
        config = load_config()
    output_dir = run_output_dir(config)
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(
            f"{output_dir.relative_to(REPO_ROOT)} already holds output; the test "
            "set is scored once"
        )

    stems = list(config["raw_counts"])
    scorers_by_stem = {stem: SCORERS if stem == MAIN_STEM else MODELS for stem in stems}
    required = [frozen_test_indices_path(stem, config) for stem in stems]
    for stem, scorers in scorers_by_stem.items():
        required += [frozen_model_path(stem, scorer, config) for scorer in scorers]
    for scorer in SCORERS:
        required.append(calibrator_path(MAIN_STEM, scorer, config))
        required.append(thresholds_path(MAIN_STEM, scorer, config))
    missing = [
        str(path.relative_to(REPO_ROOT)) for path in required if not path.exists()
    ]
    if missing:
        raise FileNotFoundError("the test run needs " + ", ".join(missing))

    models = {
        stem: {
            scorer: joblib.load(frozen_model_path(stem, scorer, config))
            for scorer in scorers
        }
        for stem, scorers in scorers_by_stem.items()
    }
    calibrators = {
        scorer: load_calibrator(MAIN_STEM, scorer, config) for scorer in SCORERS
    }
    thresholds = {
        scorer: load_thresholds(MAIN_STEM, scorer, config) for scorer in SCORERS
    }
    frames = {stem: load_test_set(stem, config) for stem in stems}

    e1 = score_test_set(
        models[MAIN_STEM], calibrators, thresholds, frames[MAIN_STEM], config
    )
    # The 5year predictions are the E1 ones; the files are never pooled.
    predictions = {
        stem: predict_test_rows(
            models[stem], frames[stem], calibrators if stem == MAIN_STEM else None
        )
        for stem in stems
    }
    parts = {
        (stem, model): frame[frame["scorer"] == model]
        for stem, frame in predictions.items()
        for model in MODELS
    }
    e2 = {
        stem: {
            model: rank_metrics(
                parts[stem, model]["label"], parts[stem, model]["score"]
            )
            for model in MODELS
        }
        for stem in stems
    }
    h3 = {
        model: h3_test(
            parts[MAIN_STEM, model]["label"],
            parts[MAIN_STEM, model]["score"],
            parts[H3_STEM, model]["label"],
            parts[H3_STEM, model]["score"],
            config["bootstrap"]["seed"],
            config["bootstrap"]["n_resamples"],
        )
        for model in MODELS
    }
    metrics = {"e1": e1, "e2": e2, "h3": h3}

    output_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for stem, frame in predictions.items():
        path = output_dir / f"{stem}_predictions.csv"
        # Mode "x" fails rather than overwrite a file.
        frame.to_csv(path, index=False, mode="x")
        written.append(path)
    path = output_dir / "metrics.json"
    with path.open("x", encoding="utf-8") as handle:
        handle.write(json.dumps(metrics, indent=2, sort_keys=True) + "\n")
    written.append(path)
    return written
