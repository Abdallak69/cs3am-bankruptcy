"""xgb_model.py draws the search configurations, makes out of fold predictions
that pass the shared validation, fits the preprocessor and the early stopping
rows on fitting rows only, and freezes and refits the winning configuration.
The configuration is shrunk (few trees, few configurations) so the tests run
in seconds; the real search settings live in config.yaml."""

import copy
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import pytest

import src.xgb_model as xgb_model
from src.config import load_config
from src.evaluate import (
    cv_metrics,
    frozen_model_path,
    load_oof_predictions,
    validate_oof_predictions,
)
from src.load import FEATURES, LABEL
from src.preprocess import RatioPreprocessor
from src.split import cv_folds, inner_split, load_training_set

STEM = "5year"
OTHER_STEM = "1year"
PARAMS: dict[str, Any] = {
    "class_weighting": True,
    "max_depth": 3,
    "learning_rate": 0.3,
    "subsample": 1.0,
    "colsample_bytree": 1.0,
    "min_child_weight": 1,
}


def fast_config(tmp_path: Path | None = None) -> dict[str, Any]:
    """Return the project configuration shrunk for testing.

    Args:
        tmp_path: If given, the metrics, models and out of fold predictions
            are written here instead of into the repository.
    """
    config = copy.deepcopy(load_config())
    config["xgboost"].update(n_configs=3, max_trees=20, early_stopping_rounds=5)
    config["xgboost"]["search_space"] = {
        "class_weighting": [False, True],
        "max_depth": [2, 3],
        "learning_rate": [0.3],
        "subsample": [1.0],
        "colsample_bytree": [1.0],
        "min_child_weight": [1],
    }
    if tmp_path is not None:
        config["paths"]["metrics_dir"] = (tmp_path / "metrics").as_posix()
        config["paths"]["models_dir"] = (tmp_path / "models").as_posix()
        config["paths"]["oof_predictions_pattern"] = (
            tmp_path / "oof" / "{stem}_{scorer}.csv"
        ).as_posix()
    return config


class RecordingPreprocessor(RatioPreprocessor):
    """Preprocessor that appends the row_ids of every fit to self.log."""

    def fit(self, X: pd.DataFrame, y: object = None) -> "RecordingPreprocessor":
        self.log.append(X.index)
        return super().fit(X, y)


@pytest.fixture(scope="module")
def run() -> tuple[pd.DataFrame, list[int]]:
    return xgb_model.oof_xgboost(STEM, PARAMS, config=fast_config())


def test_sample_configs_are_distinct_repeatable_and_in_the_space() -> None:
    config = fast_config()
    space = config["xgboost"]["search_space"]

    drawn = xgb_model.sample_configs(config)

    assert len(drawn) == config["xgboost"]["n_configs"]
    assert len({tuple(sorted(d.items())) for d in drawn}) == len(drawn)
    assert drawn == xgb_model.sample_configs(config)
    for params in drawn:
        assert set(params) == set(space)
        assert all(params[name] in space[name] for name in space)


def test_sample_configs_refuses_more_than_the_grid_holds() -> None:
    config = fast_config()
    config["xgboost"]["n_configs"] = 5  # the shrunk grid has 4 combinations

    with pytest.raises(ValueError):
        xgb_model.sample_configs(config)


def test_positive_class_weight_is_negatives_over_positives() -> None:
    labels = pd.Series([0, 0, 0, 0, 0, 0, 1, 1])

    assert xgb_model.positive_class_weight(labels) == 3.0
    with pytest.raises(ValueError):
        xgb_model.positive_class_weight(pd.Series([0, 0, 0]))


def test_class_weighting_and_early_stopping_settings_reach_the_model() -> None:
    config = fast_config()
    labels = pd.Series([0, 0, 0, 0, 0, 0, 1, 1])
    unweighted = {**PARAMS, "class_weighting": False}

    weighted = xgb_model.build_model(PARAMS, labels, 20, 42, config, True)
    plain = xgb_model.build_model(unweighted, labels, 20, 42, config, False)

    assert weighted.get_params()["scale_pos_weight"] == 3.0
    assert weighted.get_params()["early_stopping_rounds"] == 5
    assert plain.get_params()["scale_pos_weight"] == 1.0
    assert plain.get_params()["early_stopping_rounds"] is None


def test_predictions_pass_validation(run: tuple[pd.DataFrame, list[int]]) -> None:
    predictions, _ = run

    assert (predictions["scorer"] == "xgboost").all()
    validate_oof_predictions(predictions, STEM, fast_config())
    assert cv_metrics(predictions)["mean"]["roc_auc"] > 0.5


def test_one_trees_count_per_fold_within_the_cap(
    run: tuple[pd.DataFrame, list[int]],
) -> None:
    _, trees_kept = run

    assert len(trees_kept) == len(cv_folds(STEM, fast_config()))
    assert all(1 <= n <= fast_config()["xgboost"]["max_trees"] for n in trees_kept)


def test_preprocessor_is_fitted_on_fitting_rows_only() -> None:
    log: list[pd.Index] = []

    def recording_preprocessor() -> RecordingPreprocessor:
        preprocessor = RecordingPreprocessor().set_output(transform="pandas")
        preprocessor.log = log
        return preprocessor

    config = fast_config()
    xgb_model.oof_xgboost(STEM, PARAMS, recording_preprocessor, config)

    folds = cv_folds(STEM, config)
    assert len(log) == len(folds)
    for fitted_on, (_, _, fit_row_ids, score_row_ids) in zip(log, folds):
        assert fitted_on.sort_values().equals(fit_row_ids)
        assert fitted_on.intersection(score_row_ids).empty


def test_early_stopping_rows_come_from_the_fitting_rows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen = []

    def recording_inner_split(
        fit_rows: pd.DataFrame, config: dict[str, Any] | None = None
    ) -> tuple[pd.Index, pd.Index]:
        train_ids, stop_ids = inner_split(fit_rows, config)
        seen.append((fit_rows.index, train_ids, stop_ids))
        return train_ids, stop_ids

    monkeypatch.setattr(xgb_model, "inner_split", recording_inner_split)
    config = fast_config()
    xgb_model.oof_xgboost(STEM, PARAMS, config=config)

    folds = cv_folds(STEM, config)
    assert len(seen) == len(folds)
    for (fit_index, train_ids, stop_ids), (_, _, fit_row_ids, score_row_ids) in zip(
        seen, folds
    ):
        assert fit_index.sort_values().equals(fit_row_ids)
        assert train_ids.union(stop_ids).equals(fit_row_ids)
        assert train_ids.intersection(stop_ids).empty
        assert stop_ids.intersection(score_row_ids).empty


def test_search_ranks_by_mean_pr_auc_and_resumes_a_saved_run(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    config = fast_config(tmp_path)

    results = xgb_model.run_search(STEM, config=config)

    scores = [result["mean_pr_auc"] for result in results]
    assert scores == sorted(scores, reverse=True)
    in_draw_order = sorted(results, key=lambda result: result["config_id"])
    assert [r["params"] for r in in_draw_order] == xgb_model.sample_configs(config)

    calls: list[int] = []
    original = xgb_model.oof_xgboost

    def counting(*args: Any, **kwargs: Any) -> Any:
        calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(xgb_model, "oof_xgboost", counting)
    assert xgb_model.run_search(STEM, config=config) == results
    assert calls == []


def test_freeze_saves_predictions_and_the_median_trees_count(tmp_path: Path) -> None:
    config = fast_config(tmp_path)
    results = xgb_model.run_search(STEM, config=config)

    frozen = xgb_model.freeze_best(STEM, results, config=config)

    assert frozen["params"] == results[0]["params"]
    median = int(round(float(np.median(frozen["trees_kept_per_fold"]))))
    assert frozen["n_trees"] == max(1, median)
    assert xgb_model.load_frozen(STEM, config) == frozen
    saved = load_oof_predictions(STEM, "xgboost", config)
    assert cv_metrics(saved)["mean"]["pr_auc"] == pytest.approx(frozen["mean_pr_auc"])


def test_final_fit_has_exactly_the_frozen_trees_and_scores_rows(
    tmp_path: Path,
) -> None:
    config = fast_config(tmp_path)
    frozen = {"params": PARAMS, "n_trees": 7}
    training = load_training_set(STEM, config)

    path = xgb_model.fit_final(STEM, frozen, 42, config=config)
    pipeline = joblib.load(path).pipeline

    assert pipeline["model"].get_booster().num_boosted_rounds() == 7
    expected_weight = xgb_model.positive_class_weight(training[LABEL])
    assert pipeline["model"].get_params()["scale_pos_weight"] == expected_weight
    scores = xgb_model.risk_scores(pipeline, training[FEATURES])
    assert scores.shape == (len(training),)
    assert np.isfinite(scores).all()
    bankrupt = training[LABEL].to_numpy() == 1
    assert scores[bankrupt].mean() > scores[~bankrupt].mean()


def test_frozen_configuration_is_refitted_on_each_files_own_training_rows(
    tmp_path: Path,
) -> None:
    config = fast_config(tmp_path)
    frozen = {"params": PARAMS, "n_trees": 5}

    main = joblib.load(xgb_model.fit_final(STEM, frozen, 42, config=config))
    other = joblib.load(xgb_model.fit_final(OTHER_STEM, frozen, 42, config=config))

    other_labels = load_training_set(OTHER_STEM, config)[LABEL]
    expected = xgb_model.positive_class_weight(other_labels)
    assert other.pipeline["model"].get_params()["scale_pos_weight"] == expected
    assert expected != main.pipeline["model"].get_params()["scale_pos_weight"]


def test_seed_42_model_is_saved_where_evaluate_loads_it_and_scores_raw_ratios(
    tmp_path: Path,
) -> None:
    config = fast_config(tmp_path)
    frozen = {"params": PARAMS, "n_trees": 5}
    ratios = load_training_set(STEM, config)[FEATURES]

    path = xgb_model.fit_final(STEM, frozen, 42, config=config)
    loaded = joblib.load(path)
    scores = loaded.score(ratios)  # raw ratios only, no labels

    assert path == frozen_model_path(STEM, "xgboost", config)
    assert path == xgb_model.model_path(STEM, 42, config)
    assert isinstance(loaded, xgb_model.FittedXGBoost)
    assert scores.dtype == float
    assert scores.shape == (len(ratios),)
    assert np.isfinite(scores).all()
    margins = loaded.pipeline.predict(ratios, output_margin=True)
    np.testing.assert_allclose(scores, margins)


def test_other_seeds_are_saved_apart_from_the_headline_model(tmp_path: Path) -> None:
    config = fast_config(tmp_path)
    frozen = {"params": PARAMS, "n_trees": 3}

    path = xgb_model.fit_final(STEM, frozen, 43, config=config)

    assert path.name == f"{STEM}_xgboost_seed43.joblib"
    assert path != frozen_model_path(STEM, "xgboost", config)
    assert isinstance(joblib.load(path), xgb_model.FittedXGBoost)


def test_oof_seed_changes_only_the_model(run: tuple[pd.DataFrame, list[int]]) -> None:
    default, _ = run
    same, _ = xgb_model.oof_xgboost(STEM, PARAMS, config=fast_config(), seed=42)
    # Row sampling makes the seed matter; with subsample 1.0 it would not.
    sampled = {**PARAMS, "subsample": 0.7}
    seed_42, _ = xgb_model.oof_xgboost(STEM, sampled, config=fast_config(), seed=42)
    seed_43, _ = xgb_model.oof_xgboost(STEM, sampled, config=fast_config(), seed=43)

    pd.testing.assert_frame_equal(default, same)
    pd.testing.assert_frame_equal(
        seed_42.drop(columns="score"), seed_43.drop(columns="score")
    )
    assert not np.array_equal(seed_42["score"], seed_43["score"])
