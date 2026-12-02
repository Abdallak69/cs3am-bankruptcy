"""mlp_model.py builds and trains the PyTorch MLP, makes out of fold predictions
that pass the shared harness, fits the preprocessor on inner fitting rows only,
repeats exactly for a fixed seed and draws the random search from config.yaml.
A median imputer stands in for the project preprocessor, which is not written
yet, and the epoch limits are cut so the tests run in seconds."""

import copy
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

import joblib

import numpy as np
import pandas as pd
import pytest
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import QuantileTransformer, StandardScaler
from torch import nn

import src.mlp_model as mlp
from src.config import load_config
from src.evaluate import (
    cv_metrics,
    frozen_model_path,
    load_oof_predictions,
    validate_oof_predictions,
)
from src.load import FEATURES, LABEL
from src.split import cv_folds, load_training_set

CONFIG = load_config()
STEM = "5year"

# Short runs: enough to exercise early stopping without a long test.
FAST = copy.deepcopy(CONFIG)
FAST["mlp"]["max_epochs"] = 6
FAST["mlp"]["patience"] = 2

PARAMS = mlp.MLPParams(
    class_weighting=True,
    n_layers=2,
    width=64,
    dropout=0.1,
    learning_rate=0.001,
    weight_decay=0.0001,
)


def median_imputer() -> SimpleImputer:
    return SimpleImputer(strategy="median").set_output(transform="pandas")


class RecordingImputer(SimpleImputer):
    """Median imputer that appends the row_ids of every fit to self.log."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "RecordingImputer":
        self.log.append(X.index)
        return super().fit(X, y)


def small_problem(seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(400, 5)).astype(np.float32)
    y = (x[:, 0] + 0.5 * rng.normal(size=400) > 1.0).astype(np.float32)
    return x, y


@pytest.fixture(scope="module")
def oof_run() -> tuple[pd.DataFrame, list[int]]:
    return mlp.oof_mlp(STEM, median_imputer, PARAMS, FAST)


def test_network_has_the_configured_shape() -> None:
    network = mlp.build_network(10, PARAMS)
    linear = [layer for layer in network if isinstance(layer, nn.Linear)]
    dropout = [layer for layer in network if isinstance(layer, nn.Dropout)]

    assert [(l.in_features, l.out_features) for l in linear] == [
        (10, 64),
        (64, 64),
        (64, 1),
    ]
    assert all(layer.p == 0.1 for layer in dropout) and len(dropout) == 2


def test_pos_weight_is_negatives_over_positives_or_one() -> None:
    labels = np.array([0, 0, 0, 1], dtype=np.float32)
    off = mlp.MLPParams(**{**PARAMS.__dict__, "class_weighting": False})

    assert mlp.pos_weight(labels, PARAMS).item() == pytest.approx(3.0)
    assert mlp.pos_weight(labels, off).item() == 1.0


def test_same_seed_gives_identical_scores() -> None:
    x, y = small_problem()
    first, _ = mlp.train_network(x, y, PARAMS, 42, FAST, n_epochs=3)
    second, _ = mlp.train_network(x, y, PARAMS, 42, FAST, n_epochs=3)
    other, _ = mlp.train_network(x, y, PARAMS, 43, FAST, n_epochs=3)

    assert np.array_equal(mlp.predict_logits(first, x), mlp.predict_logits(second, x))
    assert not np.array_equal(
        mlp.predict_logits(first, x), mlp.predict_logits(other, x)
    )


def test_early_stopping_returns_an_epoch_within_the_limit() -> None:
    x, y = small_problem()
    stop_x, stop_y = small_problem(seed=1)
    _, best_epoch = mlp.train_network(
        x, y, PARAMS, 42, FAST, stop_x=stop_x, stop_y=stop_y
    )

    assert 1 <= best_epoch <= FAST["mlp"]["max_epochs"]


def test_training_needs_stopping_rows_or_an_epoch_count() -> None:
    x, y = small_problem()
    with pytest.raises(ValueError):
        mlp.train_network(x, y, PARAMS, 42, FAST)


def test_predictions_pass_validation(oof_run: tuple[pd.DataFrame, list[int]]) -> None:
    predictions, best_epochs = oof_run

    assert (predictions["scorer"] == "mlp").all()
    validate_oof_predictions(predictions, STEM, CONFIG)
    assert len(best_epochs) == len(cv_folds(STEM, CONFIG))


def test_preprocessor_is_fitted_on_inner_fitting_rows_only() -> None:
    log: list[pd.Index] = []

    def recording_imputer() -> RecordingImputer:
        imputer = RecordingImputer(strategy="median").set_output(transform="pandas")
        imputer.log = log
        return imputer

    config = copy.deepcopy(FAST)
    config["mlp"]["max_epochs"] = 1
    mlp.oof_mlp(STEM, recording_imputer, PARAMS, config)

    folds = cv_folds(STEM, config)
    assert len(log) == len(folds)
    for fitted_on, (_, _, fit_row_ids, score_row_ids) in zip(log, folds):
        # Inside the fold's fitting rows, minus the 15% early stopping rows.
        assert fitted_on.isin(fit_row_ids).all()
        assert fitted_on.intersection(score_row_ids).empty
        expected = len(fit_row_ids) * (1 - config["cv"]["inner_val_fraction"])
        assert len(fitted_on) == pytest.approx(expected, abs=1)


def test_search_space_comes_from_config() -> None:
    configurations = mlp.sample_configurations(CONFIG)
    space = CONFIG["mlp"]["search"]
    low, high = space["weight_decay"]

    assert len(configurations) == CONFIG["mlp"]["n_configurations"]
    assert configurations == mlp.sample_configurations(CONFIG)
    for params in configurations:
        assert params.class_weighting in space["class_weighting"]
        assert params.n_layers in space["n_layers"]
        assert params.width in space["width"]
        assert params.dropout in space["dropout"]
        assert params.learning_rate in space["learning_rate"]
        assert low <= params.weight_decay <= high


def test_search_chooses_the_highest_mean_pr_auc() -> None:
    config = copy.deepcopy(FAST)
    config["mlp"]["max_epochs"] = 2
    configurations = mlp.sample_configurations(CONFIG)[:2]

    chosen, results, _, n_epochs = mlp.search_mlp(
        STEM, median_imputer, config, configurations
    )

    best = results["mean_pr_auc"].idxmax()
    assert chosen == configurations[best]
    assert n_epochs == results.loc[best, "median_best_epoch"]


def test_median_epoch_is_a_whole_epoch_of_at_least_one() -> None:
    assert mlp.median_epoch([10, 20, 31]) == 20
    assert mlp.median_epoch([10, 21]) == 16
    assert mlp.median_epoch([0, 0]) == 1


def test_final_models_cover_every_seed() -> None:
    training = load_training_set(STEM, CONFIG)
    models = mlp.fit_final_models(training, median_imputer, PARAMS, 2, FEATURES, CONFIG)

    assert sorted(models) == CONFIG["seeds"]["models"]
    scores = {seed: model.score(training[FEATURES]) for seed, model in models.items()}
    assert all(len(s) == len(training) for s in scores.values())
    assert not np.array_equal(scores[42], scores[43])


def tmp_config(tmp_path: Path) -> dict[str, Any]:
    """Return FAST with two configurations and every output under tmp_path."""
    config = copy.deepcopy(FAST)
    config["mlp"].update(n_configurations=2, max_epochs=3, patience=1)
    config["paths"]["metrics_dir"] = (tmp_path / "metrics").as_posix()
    config["paths"]["models_dir"] = (tmp_path / "models").as_posix()
    config["paths"]["oof_predictions_pattern"] = (
        tmp_path / "oof" / "{stem}_{scorer}.csv"
    ).as_posix()
    return config


def test_make_scaler_gives_standard_or_quantile_to_normal() -> None:
    assert isinstance(mlp.make_scaler("standard", 42), StandardScaler)
    quantile = mlp.make_scaler("quantile", 42)
    assert isinstance(quantile, QuantileTransformer)
    assert quantile.output_distribution == "normal"
    with pytest.raises(ValueError):
        mlp.make_scaler("robust", 42)


def test_search_freezes_the_better_scaler_and_saves_its_predictions(
    tmp_path: Path,
) -> None:
    config = tmp_config(tmp_path)

    frozen = mlp.run_search(STEM, median_imputer, config)

    chosen = frozen["scaler_mean_pr_auc"]
    assert frozen["scaler"] in mlp.SCALERS
    if chosen["quantile"] > chosen["standard"]:
        assert frozen["scaler"] == "quantile"
    else:
        assert frozen["scaler"] == "standard"
    assert frozen["n_epochs"] == mlp.median_epoch(frozen["best_epoch_per_fold"])
    assert mlp.load_frozen(STEM, config) == frozen
    assert mlp.metrics_path(f"{STEM}_mlp_search", config).exists()
    assert mlp.metrics_path(f"{STEM}_mlp_cv", config).exists()
    saved = load_oof_predictions(STEM, "mlp", config)
    validate_oof_predictions(saved, STEM, config)
    assert cv_metrics(saved)["mean"]["pr_auc"] == pytest.approx(frozen["mean_pr_auc"])
    assert frozen["mean_pr_auc"] == pytest.approx(chosen[frozen["scaler"]])


def test_seed_42_model_is_saved_where_evaluate_loads_it_and_scores_raw_ratios(
    tmp_path: Path,
) -> None:
    config = tmp_config(tmp_path)
    frozen = {"params": asdict(PARAMS), "n_epochs": 2, "scaler": "quantile"}
    ratios = load_training_set(STEM, config)[FEATURES]

    paths = mlp.fit_final(STEM, frozen, [42, 43], median_imputer, config)
    loaded = joblib.load(paths[0])
    scores = loaded.score(ratios)  # raw ratios only, no labels

    assert paths[0] == frozen_model_path(STEM, "mlp", config)
    assert paths[0] == mlp.model_path(STEM, 42, config)
    assert paths[1].name == f"{STEM}_mlp_seed43.joblib"
    assert isinstance(loaded, mlp.FittedMLP)
    assert isinstance(loaded.scaler, QuantileTransformer)
    assert scores.shape == (len(ratios),)
    assert np.isfinite(scores).all()


def test_e2_refit_uses_the_frozen_epochs_on_each_files_own_training_rows(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    config = tmp_config(tmp_path)
    frozen = {"params": asdict(PARAMS), "n_epochs": 3, "scaler": "standard"}
    seen = []
    original = mlp.fit_final_models

    def recording(training: pd.DataFrame, *args: Any, **kwargs: Any) -> Any:
        seen.append((training, args[2], kwargs["scaler"], list(kwargs["seeds"])))
        return original(training, *args, **kwargs)

    monkeypatch.setattr(mlp, "fit_final_models", recording)
    mlp.fit_final("1year", frozen, [42], median_imputer, config)

    training, n_epochs, scaler, seeds = seen[0]
    expected = load_training_set("1year", config)
    assert training.index.equals(expected.index)
    assert training[LABEL].equals(expected[LABEL])
    assert (n_epochs, scaler, seeds) == (3, "standard", [42])
    assert frozen_model_path("1year", "mlp", config).exists()


def test_recording_history_leaves_the_network_unchanged() -> None:
    x, y = small_problem()
    stop_x, stop_y = small_problem(seed=1)
    history: list[dict[str, float]] = []

    plain, plain_best = mlp.train_network(x, y, PARAMS, 42, FAST, stop_x, stop_y)
    recorded, recorded_best = mlp.train_network(
        x, y, PARAMS, 42, FAST, stop_x, stop_y, history=history
    )

    assert plain_best == recorded_best
    np.testing.assert_array_equal(
        mlp.predict_logits(plain, x), mlp.predict_logits(recorded, x)
    )
    assert [entry["epoch"] for entry in history] == list(range(1, len(history) + 1))
    best = max(history, key=lambda entry: entry["stop_pr_auc"])
    assert best["epoch"] == recorded_best


def test_oof_seed_changes_only_the_network(
    oof_run: tuple[pd.DataFrame, list[int]],
) -> None:
    default, _ = oof_run
    same, _ = mlp.oof_mlp(STEM, median_imputer, PARAMS, FAST, seed=42)
    other, _ = mlp.oof_mlp(STEM, median_imputer, PARAMS, FAST, seed=43)

    pd.testing.assert_frame_equal(default, same)
    pd.testing.assert_frame_equal(
        default.drop(columns="score"), other.drop(columns="score")
    )
    assert not np.array_equal(default["score"], other["score"])


def test_training_curves_write_the_json_and_figure(tmp_path: Path) -> None:
    config = tmp_config(tmp_path)
    config["paths"]["results_dir"] = tmp_path.as_posix()
    frozen = {"params": asdict(PARAMS), "n_epochs": 2, "scaler": "quantile"}
    mlp.write_metrics_json(frozen, f"{STEM}_mlp_frozen", config)

    json_path, figure_path = mlp.training_curves(STEM, median_imputer, config)

    saved = json.loads(json_path.read_text())
    assert saved["frozen_n_epochs"] == 2
    assert 1 <= saved["best_epoch"] <= config["mlp"]["max_epochs"]
    assert len(saved["history"]) >= saved["best_epoch"]
    assert figure_path.name == f"appendix_mlp_training_curves_{STEM}.png"
    assert figure_path.is_file()
