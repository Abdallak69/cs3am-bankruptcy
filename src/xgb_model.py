"""Model 1: XGBoost, tuned by random search on the shared cross validation folds.

The workflow has three commands, run from the repository root:

    python -m src.xgb_model search   tune on 5year, save out of fold predictions
    python -m src.xgb_model final    refit on the 5year training set, five seeds
    python -m src.xgb_model e2       refit the frozen configuration on the other
                                     four files, seed 42, no retuning
    python -m src.xgb_model stability  the frozen configuration's out of fold
                                     PR AUC on each of the five seeds

Choices, each with its reason:

* Every scorer is fitted on the fitting rows of cv_folds, so the out of fold
  predictions are paired with the other four scorers.
* A new preprocessor is fitted on all the fitting rows of each fold (it never
  sees the labels or the scored rows). The inner split from split.py then
  only holds out rows for early stopping, so the model is never stopped on the
  fold being scored.
* Early stopping watches PR AUC (xgboost's aucpr), the project's primary
  metric, on the inner split and stops after early_stopping_rounds rounds
  without improvement. The best round of each fold is recorded.
* class_weighting is a tuned choice: scale_pos_weight is either 1 or
  negatives / positives of the rows the model is trained on, computed here and
  never typed in.
* The search draws n_configs distinct combinations of search_space, using the
  nominated seed, and picks the one with the highest mean PR AUC over the 15
  folds (cv_metrics). On a tie the earlier draw wins.
* The final trees count is the median over the 15 folds of the winning
  configuration's best round, as the project plan requires, so the final refit
  uses no stopping rows.
* Scores are the model's log odds (output_margin), which stay finite and keep
  the ranking, and are uncalibrated; Platt scaling is fitted elsewhere on the
  out of fold predictions.
* The test set is never read here. Each final pipeline is saved as a
  FittedXGBoost, whose score method gives these log odds. The seed 42 model
  goes to {stem}_xgboost.joblib (evaluate.frozen_model_path), the path
  evaluate.py scores once and explain.py explains; seeds 43 to 46 go to
  {stem}_xgboost_seed{seed}.joblib as stability evidence only.

Method: Chen, T. and Guestrin, C. (2016), XGBoost: A Scalable Tree Boosting
System, Proceedings of KDD 2016, 785 to 794.

Owner: Cameron.
"""

import argparse
import json
import logging
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from itertools import product
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.base import TransformerMixin
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from src.baselines import oof_scores
from src.config import REPO_ROOT, load_config
from src.evaluate import (
    cv_metrics,
    frozen_model_path,
    oof_seed_stability,
    save_oof_predictions,
    write_metrics_json,
)
from src.load import FEATURES, LABEL
from src.preprocess import make_preprocessor
from src.split import inner_split, load_training_set

logger = logging.getLogger(__name__)

Preprocessor = Callable[[], TransformerMixin]

SCORER: str = "xgboost"
# The file the configuration is tuned on; the other four only reuse it.
MAIN_STEM: str = "5year"


def sample_configs(config: dict[str, Any]) -> list[dict[str, Any]]:
    """Draw the hyperparameter combinations to try, without repeats.

    Args:
        config: Parsed project configuration, for xgboost.search_space,
            xgboost.n_configs and the nominated seed.

    Returns:
        n_configs distinct dictionaries, each giving one value for every name
        in search_space. The same configuration always gives the same list.

    Raises:
        ValueError: If n_configs is larger than the number of combinations.
    """
    settings = config["xgboost"]
    space = settings["search_space"]
    names = list(space)
    grid = list(product(*(space[name] for name in names)))
    if settings["n_configs"] > len(grid):
        raise ValueError(
            f"n_configs is {settings['n_configs']} but search_space has only "
            f"{len(grid)} combinations"
        )
    rng = np.random.default_rng(config["seeds"]["nominated"])
    chosen = rng.choice(len(grid), size=settings["n_configs"], replace=False)
    return [dict(zip(names, grid[int(i)])) for i in chosen]


def positive_class_weight(labels: pd.Series) -> float:
    """Compute negatives divided by positives.

    Args:
        labels: Class labels, 1 for bankrupt and 0 otherwise.

    Returns:
        The number of 0 labels divided by the number of 1 labels.

    Raises:
        ValueError: If there is no bankrupt row.
    """
    positives = int((labels == 1).sum())
    if positives == 0:
        raise ValueError("cannot weight the positive class: no bankrupt rows")
    return (len(labels) - positives) / positives


def build_model(
    params: dict[str, Any],
    training_labels: pd.Series,
    n_trees: int,
    seed: int,
    config: dict[str, Any],
    early_stopping: bool,
) -> XGBClassifier:
    """Build one unfitted XGBoost classifier from a drawn configuration.

    Args:
        params: One configuration from sample_configs.
        training_labels: Labels of the rows the model will be trained on,
            for scale_pos_weight when class_weighting is true.
        n_trees: Most trees to grow. Early stopping may use fewer.
        seed: Random seed of the model.
        config: Parsed project configuration, for the early stopping rounds
            and the number of threads.
        early_stopping: Whether the fit stops early on an evaluation set. If
            true, fit must be given an eval_set.

    Returns:
        The unfitted classifier.
    """
    weight = (
        positive_class_weight(training_labels) if params["class_weighting"] else 1.0
    )
    return XGBClassifier(
        n_estimators=n_trees,
        learning_rate=params["learning_rate"],
        max_depth=params["max_depth"],
        subsample=params["subsample"],
        colsample_bytree=params["colsample_bytree"],
        min_child_weight=params["min_child_weight"],
        scale_pos_weight=weight,
        tree_method="hist",
        eval_metric="aucpr",
        early_stopping_rounds=(
            config["xgboost"]["early_stopping_rounds"] if early_stopping else None
        ),
        n_jobs=config["num_threads"],
        random_state=seed,
        verbosity=0,
    )


def oof_xgboost(
    stem: str,
    params: dict[str, Any],
    preprocessor: Preprocessor = make_preprocessor,
    config: dict[str, Any] | None = None,
    seed: int | None = None,
) -> tuple[pd.DataFrame, list[int]]:
    """Make the out of fold predictions of one configuration, seed 42 by default.

    In each fold a new preprocessor is fitted on the fitting rows, the inner
    split holds out rows for early stopping, and the model is scored on the
    fold's own rows, which neither the preprocessor nor the stopping rule
    has seen.

    Args:
        stem: File name without extension, e.g. 5year.
        params: One configuration from sample_configs.
        preprocessor: Returns a new unfitted preprocessing transformer.
        config: Parsed project configuration. Read from config.yaml if None.
        seed: Seed of the model only; the folds and inner splits always use
            the nominated seed. The nominated seed if None.

    Returns:
        The out of fold predictions in PREDICTION_COLUMNS with scorer
        xgboost, and the number of trees kept in each fold (the best round
        plus one) in fold order.
    """
    if config is None:
        config = load_config()
    if seed is None:
        seed = config["seeds"]["nominated"]
    trees_kept: list[int] = []

    def fit_and_score(
        fit_x: pd.DataFrame, fit_y: pd.Series, score_x: pd.DataFrame
    ) -> np.ndarray:
        """Fit on the fold's fitting rows; return log odds of its scored rows."""
        transformer = preprocessor().fit(fit_x, fit_y)
        fit_ratios = transformer.transform(fit_x)
        train_ids, stop_ids = inner_split(fit_y.to_frame(), config)
        model = build_model(
            params,
            fit_y.loc[train_ids],
            config["xgboost"]["max_trees"],
            seed,
            config,
            True,
        )
        model.fit(
            fit_ratios.loc[train_ids],
            fit_y.loc[train_ids],
            eval_set=[(fit_ratios.loc[stop_ids], fit_y.loc[stop_ids])],
            verbose=False,
        )
        kept = int(model.best_iteration) + 1
        trees_kept.append(kept)
        return model.predict(
            transformer.transform(score_x),
            output_margin=True,
            iteration_range=(0, kept),
        )

    return oof_scores(stem, SCORER, fit_and_score, config), trees_kept


def metrics_path(name: str, config: dict[str, Any]) -> Path:
    """Locate a JSON file in the metrics folder.

    Args:
        name: File name without extension, e.g. 5year_xgboost_frozen.
        config: Parsed project configuration.

    Returns:
        The path of the file, which may not exist yet.
    """
    return REPO_ROOT / config["paths"]["metrics_dir"] / f"{name}.json"


def run_search(
    stem: str,
    preprocessor: Preprocessor = make_preprocessor,
    config: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Run every drawn configuration on the 15 folds and rank them.

    The summary of each configuration is saved to <stem>_xgboost_search.json
    as soon as it finishes. If the run is interrupted, running it again skips
    the configurations already saved, provided the same draw is made.

    Args:
        stem: File name without extension, e.g. 5year.
        preprocessor: Returns a new unfitted preprocessing transformer.
        config: Parsed project configuration. Read from config.yaml if None.

    Returns:
        One summary per configuration, best first: its config_id (position in
        the draw), params, mean_pr_auc, std_pr_auc, mean_roc_auc and
        median_trees over the folds. Ranked by mean_pr_auc, earlier draw first
        on a tie.
    """
    if config is None:
        config = load_config()
    name = f"{stem}_xgboost_search"
    path = metrics_path(name, config)
    saved: dict[int, dict[str, Any]] = {}
    if path.exists():
        entries = json.loads(path.read_text(encoding="utf-8"))["results"]
        saved = {entry["config_id"]: entry for entry in entries}

    drawn = sample_configs(config)
    for config_id, params in enumerate(drawn):
        if config_id in saved and saved[config_id]["params"] == params:
            logger.info("config %d of %d: already saved", config_id + 1, len(drawn))
            continue
        started = time.time()
        predictions, trees_kept = oof_xgboost(stem, params, preprocessor, config)
        summary = cv_metrics(predictions)
        saved[config_id] = {
            "config_id": config_id,
            "params": params,
            "mean_pr_auc": summary["mean"]["pr_auc"],
            "std_pr_auc": summary["std"]["pr_auc"],
            "mean_roc_auc": summary["mean"]["roc_auc"],
            "median_trees": float(np.median(trees_kept)),
        }
        logger.info(
            "config %d of %d: mean PR AUC %.4f in %.0f s",
            config_id + 1,
            len(drawn),
            saved[config_id]["mean_pr_auc"],
            time.time() - started,
        )
        write_metrics_json({"results": [saved[i] for i in sorted(saved)]}, name, config)

    results = [saved[i] for i in range(len(drawn))]
    write_metrics_json({"results": results}, name, config)
    return sorted(results, key=lambda r: (-r["mean_pr_auc"], r["config_id"]))


def freeze_best(
    stem: str,
    results: list[dict[str, Any]],
    preprocessor: Preprocessor = make_preprocessor,
    config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Freeze the winning configuration and save its out of fold predictions.

    The winner is run again on the 15 folds, so the saved predictions come
    from one fresh run, and the median number of trees kept over the folds
    becomes the fixed trees count of every later refit.

    Args:
        stem: File name without extension, e.g. 5year.
        results: The ranked summaries from run_search.
        preprocessor: Returns a new unfitted preprocessing transformer.
        config: Parsed project configuration. Read from config.yaml if None.

    Returns:
        The frozen configuration: stem, params, n_trees, the trees kept in
        each fold and the mean PR AUC. Also written to
        <stem>_xgboost_frozen.json, with the cross validation metrics in
        <stem>_xgboost_cv.json.
    """
    if config is None:
        config = load_config()
    params = results[0]["params"]
    predictions, trees_kept = oof_xgboost(stem, params, preprocessor, config)
    save_oof_predictions(predictions, stem, config)
    summary = cv_metrics(predictions)
    write_metrics_json(summary, f"{stem}_xgboost_cv", config)

    frozen = {
        "stem": stem,
        "params": params,
        "n_trees": max(1, int(round(float(np.median(trees_kept))))),
        "trees_kept_per_fold": trees_kept,
        "mean_pr_auc": summary["mean"]["pr_auc"],
    }
    write_metrics_json(frozen, f"{stem}_xgboost_frozen", config)
    logger.info(
        "%s: froze %s with %d trees, mean PR AUC %.4f",
        stem,
        params,
        frozen["n_trees"],
        frozen["mean_pr_auc"],
    )
    return frozen


def load_frozen(stem: str, config: dict[str, Any] | None = None) -> dict[str, Any]:
    """Read the frozen configuration written by freeze_best.

    Args:
        stem: File name of the file it was tuned on, e.g. 5year.
        config: Parsed project configuration. Read from config.yaml if None.

    Returns:
        The frozen configuration, with params and n_trees.

    Raises:
        FileNotFoundError: If the search has not been run and frozen yet.
    """
    if config is None:
        config = load_config()
    path = metrics_path(f"{stem}_xgboost_frozen", config)
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found; run python -m src.xgb_model search first"
        )
    return json.loads(path.read_text(encoding="utf-8"))


@dataclass
class FittedXGBoost:
    """A final XGBoost model with the preprocessor it was trained behind.

    Used by evaluate.run_test and explain.run_shap through score; it never
    reads the test indices.

    Attributes:
        pipeline: The fitted preprocess and model Pipeline from fit_final.
    """

    pipeline: Pipeline

    def score(self, x: pd.DataFrame) -> np.ndarray:
        """Return the uncalibrated risk score of each row of raw ratios.

        Args:
            x: Raw ratios, Attr1 to Attr64.

        Returns:
            The log odds of bankruptcy of each row; higher means more likely
            bankrupt. No labels are needed.
        """
        return risk_scores(self.pipeline, x)


def model_path(stem: str, seed: int, config: dict[str, Any]) -> Path:
    """Locate the saved model of one file and seed.

    Args:
        stem: File name without extension, e.g. 5year.
        seed: Seed the model was trained with.
        config: Parsed project configuration.

    Returns:
        The path of the joblib file, which may not exist yet:
        evaluate.frozen_model_path ({stem}_xgboost.joblib) for the nominated
        seed, which evaluate.py and explain.py load, and
        {stem}_xgboost_seed{seed}.joblib for the other seeds.
    """
    if seed == config["seeds"]["nominated"]:
        return frozen_model_path(stem, SCORER, config)
    return (
        REPO_ROOT / config["paths"]["models_dir"] / f"{stem}_xgboost_seed{seed}.joblib"
    )


def fit_final(
    stem: str,
    frozen: dict[str, Any],
    seed: int,
    preprocessor: Preprocessor = make_preprocessor,
    config: dict[str, Any] | None = None,
) -> Path:
    """Fit the frozen configuration on a whole training set and save it.

    The preprocessor and the model are fitted together on every training row
    of the file, with exactly n_trees trees and no early stopping. The test
    rows are not read.

    Args:
        stem: File name without extension, e.g. 5year, whose training rows
            are used.
        frozen: The frozen configuration from freeze_best or load_frozen.
        seed: Random seed of the model.
        preprocessor: Returns a new unfitted preprocessing transformer.
        config: Parsed project configuration. Read from config.yaml if None.

    Returns:
        The joblib file (model_path) holding the FittedXGBoost.
    """
    if config is None:
        config = load_config()
    training = load_training_set(stem, config)
    ratios, labels = training[FEATURES], training[LABEL]
    model = build_model(
        frozen["params"], labels, frozen["n_trees"], seed, config, False
    )
    pipeline = Pipeline([("preprocess", preprocessor()), ("model", model)])
    pipeline.fit(ratios, labels)

    path = model_path(stem, seed, config)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(FittedXGBoost(pipeline), path)
    logger.info(
        "%s seed %d: fitted on %d rows with %d trees, saved %s",
        stem,
        seed,
        len(training),
        frozen["n_trees"],
        path.name,
    )
    return path


def risk_scores(pipeline: Pipeline, ratios: pd.DataFrame) -> np.ndarray:
    """Score rows with a saved pipeline, as the out of fold scores are scored.

    Args:
        pipeline: A fitted pipeline from fit_final.
        ratios: Rows with the ratio columns, as returned by load_file.

    Returns:
        The log odds of bankruptcy of each row, higher meaning riskier.
    """
    return np.asarray(pipeline.predict(ratios, output_margin=True), dtype=float)


def main(argv: Sequence[str] | None = None) -> None:
    """Run one of the commands described in the module docstring.

    Args:
        argv: Command line arguments. Read from sys.argv if None.
    """
    parser = argparse.ArgumentParser(description="XGBoost, Model 1.")
    parser.add_argument("command", choices=["search", "final", "e2", "stability"])
    arguments = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    # cv_folds and load_file log every fold and file; keep the output readable.
    for noisy in ("src.split", "src.load"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    config = load_config()
    if arguments.command == "search":
        results = run_search(MAIN_STEM, config=config)
        for rank, result in enumerate(results[:5], start=1):
            logger.info(
                "rank %d: mean PR AUC %.4f %s",
                rank,
                result["mean_pr_auc"],
                result["params"],
            )
        freeze_best(MAIN_STEM, results, config=config)
    elif arguments.command == "stability":
        frozen = load_frozen(MAIN_STEM, config)
        oof_seed_stability(
            MAIN_STEM,
            SCORER,
            lambda seed: oof_xgboost(
                MAIN_STEM, frozen["params"], config=config, seed=seed
            )[0],
            config,
        )
    elif arguments.command == "final":
        frozen = load_frozen(MAIN_STEM, config)
        for seed in config["seeds"]["models"]:
            fit_final(MAIN_STEM, frozen, seed, config=config)
    else:
        frozen = load_frozen(MAIN_STEM, config)
        for stem in config["raw_counts"]:
            if stem != MAIN_STEM:
                fit_final(stem, frozen, config["seeds"]["nominated"], config=config)


if __name__ == "__main__":
    # Run through the imported module, so saved models pickle as
    # src.xgb_model.FittedXGBoost rather than __main__.FittedXGBoost and load
    # in evaluate.py and explain.py.
    from src import xgb_model

    xgb_model.main()
