"""evaluate.py checks out of fold predictions against the shared folds, saves
and loads them, and computes and writes their cross validation metrics. Its
cost thresholds, bootstrap, hypothesis tests, DeLong test and test scoring
are checked on synthetic data only; run_test is never called."""

import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

import src.evaluate as evaluate
from src.calibrate import PlattCalibrator
from src.config import REPO_ROOT, load_config
from src.load import FEATURES, LABEL
from src.split import cv_folds, load_training_set

CONFIG = load_config()
STEM = "5year"
SCORER = "logistic"
BOOTSTRAP_SEED = CONFIG["bootstrap"]["seed"]
# Fewer resamples than config.yaml keeps the tests fast.
N_RESAMPLES = 200


@pytest.fixture(scope="module")
def predictions() -> pd.DataFrame:
    # Seeded random scores in the prediction format, one part per fold.
    training = load_training_set(STEM, CONFIG)
    rng = np.random.default_rng(CONFIG["seeds"]["nominated"])
    parts = [
        pd.DataFrame(
            {
                "row_id": score_row_ids.to_numpy(),
                "label": training.loc[score_row_ids, LABEL].to_numpy(),
                "scorer": SCORER,
                "repeat": repeat,
                "fold": fold,
                "score": rng.random(len(score_row_ids)),
            }
        )
        for repeat, fold, _, score_row_ids in cv_folds(STEM, CONFIG)
    ]
    return pd.concat(parts, ignore_index=True)


@pytest.fixture
def scratch_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    # Writes go to an empty temporary root, never to the real results/.
    monkeypatch.setattr(evaluate, "REPO_ROOT", tmp_path)
    return tmp_path


def test_valid_predictions_pass(predictions: pd.DataFrame) -> None:
    evaluate.validate_oof_predictions(predictions, STEM, CONFIG)


def test_save_then_load_returns_identical_frame(
    predictions: pd.DataFrame, scratch_root: Path
) -> None:
    path = evaluate.save_oof_predictions(predictions, STEM, CONFIG)
    loaded = evaluate.load_oof_predictions(STEM, SCORER, CONFIG)

    assert path.is_relative_to(scratch_root)
    pd.testing.assert_frame_equal(loaded, predictions, check_exact=True)


def drop_fold_column(frame: pd.DataFrame) -> pd.DataFrame:
    return frame.drop(columns="fold")


def unknown_scorer(frame: pd.DataFrame) -> pd.DataFrame:
    return frame.assign(scorer="random_forest")


def two_scorers(frame: pd.DataFrame) -> pd.DataFrame:
    frame.loc[0, "scorer"] = "mlp"
    return frame


def infinite_score(frame: pd.DataFrame) -> pd.DataFrame:
    frame.loc[0, "score"] = np.inf
    return frame


def missing_row(frame: pd.DataFrame) -> pd.DataFrame:
    return frame.drop(index=0)


def row_in_wrong_fold(frame: pd.DataFrame) -> pd.DataFrame:
    frame.loc[0, "fold"] = 1
    return frame


def wrong_label(frame: pd.DataFrame) -> pd.DataFrame:
    frame.loc[0, "label"] = 1 - frame.loc[0, "label"]
    return frame


@pytest.mark.parametrize(
    "corrupt, message",
    [
        (drop_fold_column, "expected columns"),
        (unknown_scorer, "unknown scorer"),
        (two_scorers, "one scorer per frame"),
        (infinite_score, "must be finite"),
        (missing_row, "repeat 0 fold 0 must hold exactly"),
        (row_in_wrong_fold, "repeat 0 fold 0 must hold exactly"),
        (wrong_label, "label that differs"),
    ],
)
def test_validation_rejects(
    predictions: pd.DataFrame,
    corrupt: Callable[[pd.DataFrame], pd.DataFrame],
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        evaluate.validate_oof_predictions(corrupt(predictions.copy()), STEM, CONFIG)


def test_cv_metrics_gives_fifteen_folds_between_zero_and_one(
    predictions: pd.DataFrame,
) -> None:
    metrics = evaluate.cv_metrics(predictions)

    assert metrics["scorer"] == SCORER
    assert len(metrics["folds"]) == 15
    for entry in metrics["folds"]:
        assert 0 <= entry["pr_auc"] <= 1
        assert 0 <= entry["roc_auc"] <= 1
        assert entry["pr_auc_over_share"] == entry["pr_auc"] / entry["bankrupt_share"]
    assert set(metrics["mean"]) == set(metrics["std"]) == set(evaluate.FOLD_METRICS)


def test_perfect_score_gives_auc_of_one(predictions: pd.DataFrame) -> None:
    perfect = predictions.assign(score=predictions["label"].astype(float))
    metrics = evaluate.cv_metrics(perfect)

    for entry in metrics["folds"]:
        assert entry["pr_auc"] == entry["roc_auc"] == 1
    assert metrics["mean"]["pr_auc"] == metrics["mean"]["roc_auc"] == 1


def test_write_metrics_json(predictions: pd.DataFrame, scratch_root: Path) -> None:
    metrics = evaluate.cv_metrics(predictions)
    name = "test_write_metrics_json"
    path = evaluate.write_metrics_json(metrics, name, CONFIG)

    assert path == scratch_root / CONFIG["paths"]["metrics_dir"] / f"{name}.json"
    assert json.loads(path.read_text(encoding="utf-8")) == metrics
    assert not (REPO_ROOT / CONFIG["paths"]["metrics_dir"] / f"{name}.json").exists()


@pytest.fixture
def rng() -> np.random.Generator:
    return np.random.default_rng(CONFIG["seeds"]["nominated"])


def synthetic_labels(
    rng: np.random.Generator, n_rows: int = 400, n_bankrupt: int = 40
) -> np.ndarray:
    labels = np.zeros(n_rows, dtype=int)
    labels[:n_bankrupt] = 1
    return rng.permutation(labels)


def informative_scores(labels: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    # Bankrupt rows score about two standard deviations higher.
    return 2 * labels + rng.normal(size=len(labels))


def test_bootstrap_keeps_class_counts_and_repeats(rng: np.random.Generator) -> None:
    labels = synthetic_labels(rng)
    indices = evaluate.stratified_bootstrap_indices(labels, N_RESAMPLES, BOOTSTRAP_SEED)
    again = evaluate.stratified_bootstrap_indices(labels, N_RESAMPLES, BOOTSTRAP_SEED)

    assert indices.shape == (N_RESAMPLES, len(labels))
    assert (labels[indices].sum(axis=1) == labels.sum()).all()
    np.testing.assert_array_equal(indices, again)
    # With replacement, so some resample repeats a row.
    assert any(len(np.unique(rows)) < len(rows) for rows in indices)


def test_percentile_interval_on_known_data() -> None:
    assert evaluate.percentile_interval(np.arange(1001.0)) == (25.0, 975.0)


def test_identical_scores_give_zero_difference_interval(
    rng: np.random.Generator,
) -> None:
    labels = synthetic_labels(rng)
    scores = rng.random(len(labels))
    indices = evaluate.stratified_bootstrap_indices(labels, N_RESAMPLES, BOOTSTRAP_SEED)

    h2 = evaluate.h2_verdict(labels, scores, scores.copy(), indices)
    h1 = evaluate.h1_comparisons(
        labels, {scorer: scores.copy() for scorer in evaluate.SCORERS}, indices
    )

    assert h2["difference"] == h2["low"] == h2["high"] == 0
    assert h2["verdict"] == "xgboost matches" and h2["passed"]
    for result in h1.values():
        assert result["difference"] == result["low"] == result["high"] == 0
        assert not result["passed"]


def test_clearly_better_scorer_passes_h1(rng: np.random.Generator) -> None:
    labels = synthetic_labels(rng)
    scores = {
        "xgboost": informative_scores(labels, rng),
        "mlp": informative_scores(labels, rng),
        "original_z": rng.random(len(labels)),
        "refitted_z": rng.random(len(labels)),
        "logistic": rng.random(len(labels)),
    }
    indices = evaluate.stratified_bootstrap_indices(labels, N_RESAMPLES, BOOTSTRAP_SEED)

    results = evaluate.h1_comparisons(labels, scores, indices)

    assert set(results) == {
        f"{model}_minus_{comparator}"
        for model in ("xgboost", "mlp")
        for comparator in ("original_z", "refitted_z", "logistic")
    }
    for result in results.values():
        assert result["passed"] and result["low"] > 0
        assert result["low"] <= result["difference"] <= result["high"]
    assert results["mlp_minus_refitted_z"]["hypothesis"] == "H1b"


@pytest.mark.parametrize(
    "low, high, verdict",
    [
        (0.01, 0.1, "xgboost better"),
        (-0.1, -0.01, "mlp better"),
        (-0.04, 0.03, "xgboost matches"),
        # A lower end of exactly zero is not above zero.
        (0.0, 0.05, "xgboost matches"),
        (-0.08, 0.02, "inconclusive"),
        # A lower end of exactly -0.05 is not above -0.05.
        (-0.05, 0.02, "inconclusive"),
    ],
)
def test_h2_rule_verdicts(low: float, high: float, verdict: str) -> None:
    assert evaluate.h2_rule(low, high, margin=0.05) == verdict


def test_h2_verdict_follows_the_better_model(rng: np.random.Generator) -> None:
    labels = synthetic_labels(rng)
    good = informative_scores(labels, rng)
    weak = rng.random(len(labels))
    indices = evaluate.stratified_bootstrap_indices(labels, N_RESAMPLES, BOOTSTRAP_SEED)

    xgboost_better = evaluate.h2_verdict(labels, good, weak, indices)
    mlp_better = evaluate.h2_verdict(labels, weak, good, indices)

    assert xgboost_better["verdict"] == "xgboost better" and xgboost_better["passed"]
    assert mlp_better["verdict"] == "mlp better" and not mlp_better["passed"]


def test_h3_passes_for_a_clearly_better_first_file(rng: np.random.Generator) -> None:
    labels_5year = synthetic_labels(rng)
    labels_1year = synthetic_labels(rng, n_rows=500, n_bankrupt=25)
    scores_5year = informative_scores(labels_5year, rng)
    scores_1year = rng.random(len(labels_1year))

    result = evaluate.h3_test(
        labels_5year,
        scores_5year,
        labels_1year,
        scores_1year,
        BOOTSTRAP_SEED,
        N_RESAMPLES,
    )
    reversed_files = evaluate.h3_test(
        labels_1year,
        scores_1year,
        labels_5year,
        scores_5year,
        BOOTSTRAP_SEED,
        N_RESAMPLES,
    )

    assert result["passed"] and result["low"] > 0
    assert result["roc_auc_5year"] == roc_auc_score(labels_5year, scores_5year)
    assert result["pr_auc_over_share_5year"] > result["pr_auc_over_share_1year"]
    assert not reversed_files["passed"]


def test_delong_identical_scores_give_p_of_one(rng: np.random.Generator) -> None:
    labels = synthetic_labels(rng)
    scores = rng.random(len(labels))

    z, p = evaluate.delong_test(labels, scores, scores.copy())

    assert z == 0
    assert p == pytest.approx(1)


def test_delong_aucs_agree_with_roc_auc_score(rng: np.random.Generator) -> None:
    labels = synthetic_labels(rng)
    # Rounding creates ties, which the midranks must handle.
    good = np.round(informative_scores(labels, rng), 1)
    weak = np.round(rng.random(len(labels)), 1)

    aucs, covariance = evaluate.delong_covariance(labels, [good, weak])
    z, p = evaluate.delong_test(labels, good, weak)

    assert aucs == pytest.approx(
        [roc_auc_score(labels, good), roc_auc_score(labels, weak)]
    )
    assert covariance.shape == (2, 2)
    assert z > 0 and p < 0.001


def test_cost_thresholds_pick_the_cost_minimising_threshold() -> None:
    # Ratio 5: flagging the top three (threshold 0.35) costs 1 false alarm,
    # 0.25 per statement, the lowest. Ratio 1: thresholds 0.35 and 0.8 both
    # cost 0.25, so the tie goes to the higher, 0.8.
    probabilities = np.array([0.1, 0.4, 0.35, 0.8])
    labels = np.array([0, 0, 1, 1])

    assert evaluate.cost_thresholds(probabilities, labels, [5, 1]) == {
        5: 0.35,
        1: 0.8,
    }


def test_cost_thresholds_can_flag_nothing() -> None:
    # Ratio 1: flagging only 0.2 and flagging nothing both cost 0.5, so the
    # tie goes to the threshold above the maximum, which flags nothing.
    probabilities = np.array([0.2, 0.9])
    labels = np.array([1, 0])

    threshold = evaluate.cost_thresholds(probabilities, labels, [1])[1]

    assert threshold > probabilities.max()


@dataclass
class FakeModel:
    column: str

    def score(self, x: pd.DataFrame) -> np.ndarray:
        return x[self.column].to_numpy()


def test_score_test_set_runs_on_fake_models(rng: np.random.Generator) -> None:
    labels = synthetic_labels(rng, n_rows=300, n_bankrupt=30)
    frame = pd.DataFrame(
        rng.normal(size=(len(labels), len(FEATURES))), columns=FEATURES
    )
    frame["Attr1"] += 2 * labels
    frame[LABEL] = labels
    frame.index.name = "row_id"
    columns = {
        "original_z": "Attr2",
        "refitted_z": "Attr3",
        "logistic": "Attr4",
        "xgboost": "Attr1",
        "mlp": "Attr1",
    }
    models = {scorer: FakeModel(column) for scorer, column in columns.items()}
    calibrators = {
        scorer: PlattCalibrator(scorer, slope=1.0, intercept=-2.0) for scorer in columns
    }
    thresholds = {
        scorer: {ratio: 0.5 for ratio in CONFIG["cost_ratios"]} for scorer in columns
    }
    config = {**CONFIG, "bootstrap": {**CONFIG["bootstrap"], "n_resamples": 50}}

    metrics = evaluate.score_test_set(models, calibrators, thresholds, frame, config)

    assert set(metrics["scorers"]) == set(evaluate.SCORERS)
    for result in metrics["scorers"].values():
        assert 0 <= result["pr_auc"] <= 1 and 0 <= result["roc_auc"] <= 1
        assert 0 <= result["brier"] <= 1
        assert 0 <= result["recall_at_fpr"] <= 1
        assert 0 <= result["precision_at_fpr"] <= 1
        assert set(result["expected_cost"]) == set(CONFIG["cost_ratios"])
    assert len(metrics["h1"]) == 6
    assert metrics["h2"]["verdict"] == "xgboost matches"
    assert len(metrics["delong"]) == 7
    assert metrics["delong"]["xgboost_vs_mlp"] == {"z": 0.0, "p": 1.0}
    json.dumps(metrics)

    with pytest.raises(ValueError, match="no calibrator"):
        evaluate.score_test_set(
            models, {"xgboost": calibrators["xgboost"]}, thresholds, frame, config
        )


@dataclass
class ColumnScorer:
    """Picklable stand in for a final model: scores one ratio, sign by seed."""

    column: str
    sign: float

    def score(self, x: pd.DataFrame) -> np.ndarray:
        return self.sign * x[self.column].fillna(0).to_numpy(dtype=float)


def test_seed_model_path_matches_both_model_modules() -> None:
    import src.mlp_model as mlp_model
    import src.xgb_model as xgb_model

    for seed in CONFIG["seeds"]["models"]:
        assert evaluate.seed_model_path(
            "5year", "xgboost", seed, CONFIG
        ) == xgb_model.model_path("5year", seed, CONFIG)
        assert evaluate.seed_model_path(
            "5year", "mlp", seed, CONFIG
        ) == mlp_model.model_path("5year", seed, CONFIG)


def test_seed_stability_scores_training_rows_only(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    config = json.loads(json.dumps(CONFIG))
    config["paths"]["models_dir"] = (tmp_path / "models").as_posix()
    config["paths"]["metrics_dir"] = (tmp_path / "metrics").as_posix()
    (tmp_path / "models").mkdir()
    for number, seed in enumerate(config["seeds"]["models"]):
        model = ColumnScorer(FEATURES[number], -1.0)
        evaluate.joblib.dump(
            model, evaluate.seed_model_path("5year", "xgboost", seed, config)
        )

    def refuse(*args: object, **kwargs: object) -> None:
        raise AssertionError("the test set must not be read")

    monkeypatch.setattr(evaluate, "load_test_set", refuse)
    monkeypatch.setattr(evaluate, "frozen_test_indices_path", refuse)

    summary = evaluate.seed_stability("5year", "xgboost", config)

    training = load_training_set("5year", config)
    assert summary["n_rows"] == len(training)
    assert sorted(summary["per_seed"]) == [str(s) for s in config["seeds"]["models"]]
    pr = [entry["pr_auc"] for entry in summary["per_seed"].values()]
    assert summary["mean"]["pr_auc"] == pytest.approx(np.mean(pr))
    assert summary["std"]["pr_auc"] == pytest.approx(np.std(pr, ddof=1))
    saved = json.loads(
        (tmp_path / "metrics" / "5year_xgboost_stability.json").read_text()
    )
    assert saved["per_seed"] == summary["per_seed"]


def test_oof_seed_stability_summarises_each_seed(
    predictions: pd.DataFrame, tmp_path: Path
) -> None:
    config = json.loads(json.dumps(CONFIG))
    config["paths"]["metrics_dir"] = tmp_path.as_posix()

    def oof_for_seed(seed: int) -> pd.DataFrame:
        rng = np.random.default_rng(seed)
        noise = rng.normal(scale=0.1, size=len(predictions))
        return predictions.assign(score=predictions["score"] + noise)

    summary = evaluate.oof_seed_stability("5year", "mlp", oof_for_seed, config)

    assert sorted(summary["per_seed"]) == [str(s) for s in config["seeds"]["models"]]
    pr = [entry["pr_auc"] for entry in summary["per_seed"].values()]
    assert summary["mean"]["pr_auc"] == pytest.approx(np.mean(pr))
    assert summary["std"]["pr_auc"] == pytest.approx(np.std(pr, ddof=1))
    assert (tmp_path / "5year_mlp_oof_stability.json").is_file()
