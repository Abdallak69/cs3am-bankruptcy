"""Model 2: PyTorch MLP (deep learning).

Dataset class, training loop with BCEWithLogitsLoss and AdamW, early stopping
on inner validation split PR AUC, seed control, random search with tuned
class weighting, final refit at the median best epoch, and final models
trained on the seeds in config.yaml.

Like baselines.py, this module holds no preprocessing of its own. Every
function that fits takes a preprocessor: a callable with no arguments that
returns an unfitted sklearn transformer, which takes and returns a DataFrame.
In each fold a new one is fitted on the fitting rows only. The MLP then
standardises the preprocessed columns with a StandardScaler fitted on the
same rows (plan Section 4, preprocessing step 6).

Inside cross validation, inner_split from split.py holds out 15% of the
fold's fitting rows for early stopping. The preprocessor and scaler are
fitted on the remaining 85%, so the early stopping rows are scored like
unseen data and the fold being scored is never touched.

Settings for the search live under mlp in config.yaml. The workflow has three
commands, run from the repository root, like xgb_model.py:

    python -m src.mlp_model search   tune on 5year, choose the scaler, save
                                     the out of fold predictions and freeze
    python -m src.mlp_model final    refit on the 5year training set, five seeds
    python -m src.mlp_model e2       refit the frozen configuration on the other
                                     four files, seed 42, no retuning
    python -m src.mlp_model stability  the frozen configuration's out of fold
                                     PR AUC on each of the five seeds
    python -m src.mlp_model curves   training and validation curves of the
                                     frozen configuration (appendix figure)

The scaler after the preprocessor is StandardScaler by default. After the
search, the winning configuration is also run with a QuantileTransformer to
normal on the same folds, and the better mean PR AUC is kept (plan Section 4,
preprocessing step 6; a tie keeps StandardScaler). The seed 42 model of each
file is saved to evaluate.frozen_model_path ({stem}_mlp.joblib); seeds 43 to
46 go to {stem}_mlp_seed{seed}.joblib as stability evidence only.

Owner: Zack.
"""

import argparse
import json
import logging
import random
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.base import TransformerMixin
from sklearn.metrics import average_precision_score
from sklearn.preprocessing import QuantileTransformer, StandardScaler
from torch import nn
from torch.utils.data import DataLoader, Dataset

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
from src.figures import save_figure, training_curves_figure
from src.split import inner_split, load_training_set

logger = logging.getLogger(__name__)

Preprocessor = Callable[[], TransformerMixin]

SCORER: str = "mlp"
# The file the configuration is tuned on; the other four only reuse it.
MAIN_STEM: str = "5year"
# Scalers applied after the preprocessor; the first is the default.
SCALERS: tuple[str, ...] = ("standard", "quantile")


@dataclass(frozen=True)
class MLPParams:
    """One configuration of the MLP, as sampled by the random search.

    Attributes:
        class_weighting: If True, pos_weight is negatives / positives in the
            rows the network is trained on; if False, pos_weight is 1.
        n_layers: Number of hidden layers, 1 to 3.
        width: Units in every hidden layer.
        dropout: Dropout probability after every hidden layer.
        learning_rate: AdamW learning rate.
        weight_decay: AdamW weight decay.
    """

    class_weighting: bool
    n_layers: int
    width: int
    dropout: float
    learning_rate: float
    weight_decay: float


class RatioDataset(Dataset):
    """Preprocessed ratios and labels as float32 tensors for a DataLoader."""

    def __init__(self, features: np.ndarray, labels: np.ndarray) -> None:
        """Store the rows as tensors.

        Args:
            features: One row per statement, already preprocessed and scaled.
            labels: Class label of each row, 1 = bankrupt.
        """
        self.features = torch.tensor(features, dtype=torch.float32)
        self.labels = torch.tensor(labels, dtype=torch.float32)

    def __len__(self) -> int:
        """Return the number of rows."""
        return len(self.labels)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the features and label of one row."""
        return self.features[index], self.labels[index]


def set_seed(seed: int) -> None:
    """Seed Python, NumPy and PyTorch so a run can be repeated exactly.

    Args:
        seed: The seed, taken from config.yaml by the caller.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def build_network(n_inputs: int, params: MLPParams) -> nn.Sequential:
    """Build the MLP: hidden layers of Linear, ReLU and Dropout, then one logit.

    Args:
        n_inputs: Number of columns after preprocessing.
        params: The configuration, for the depth, width and dropout.

    Returns:
        An untrained network that outputs one logit per row.
    """
    layers: list[nn.Module] = []
    size = n_inputs
    for _ in range(params.n_layers):
        layers += [nn.Linear(size, params.width), nn.ReLU(), nn.Dropout(params.dropout)]
        size = params.width
    layers.append(nn.Linear(size, 1))
    return nn.Sequential(*layers)


def pos_weight(labels: np.ndarray, params: MLPParams) -> torch.Tensor:
    """Compute the positive class weight for BCEWithLogitsLoss.

    Args:
        labels: Labels of the rows the network is trained on.
        params: The configuration, for whether class weighting is on.

    Returns:
        negatives / positives in labels if class weighting is on, else 1, as
        a one element tensor.
    """
    if not params.class_weighting:
        return torch.tensor([1.0])
    positives = labels.sum()
    return torch.tensor([(len(labels) - positives) / positives], dtype=torch.float32)


def predict_logits(network: nn.Module, features: np.ndarray) -> np.ndarray:
    """Score rows with a network in evaluation mode (dropout off).

    Args:
        network: A trained network from build_network.
        features: Preprocessed and scaled rows.

    Returns:
        One logit per row; higher means more likely bankrupt.
    """
    network.eval()
    with torch.no_grad():
        inputs = torch.as_tensor(features, dtype=torch.float32)
        return network(inputs).squeeze(1).numpy()


def train_network(
    train_x: np.ndarray,
    train_y: np.ndarray,
    params: MLPParams,
    seed: int,
    config: dict[str, Any],
    stop_x: np.ndarray | None = None,
    stop_y: np.ndarray | None = None,
    n_epochs: int | None = None,
    history: list[dict[str, float]] | None = None,
) -> tuple[nn.Sequential, int]:
    """Train one network, with early stopping or for a fixed number of epochs.

    With stop_x and stop_y, the network trains for up to mlp.max_epochs and
    stops once PR AUC on the early stopping rows has not improved for
    mlp.patience epochs; the weights of the best epoch are restored. Without
    them, it trains for exactly n_epochs, as in the final refit.

    Args:
        train_x: Preprocessed and scaled rows to train on.
        train_y: Their labels.
        params: The configuration.
        seed: Seed for the weight initialisation, dropout and batch order.
        config: Parsed project configuration, for the mlp settings.
        stop_x: Preprocessed and scaled early stopping rows, or None.
        stop_y: Their labels, or None.
        n_epochs: Epochs to train for when there are no early stopping rows.
        history: If a list is given with early stopping rows, one entry per
            epoch is appended: epoch, mean training loss, loss and PR AUC on
            the early stopping rows. Recording uses no random numbers, so
            the trained network is the same with or without it.

    Returns:
        The trained network and its best epoch, counted from 1 (n_epochs
        when training for a fixed number of epochs).

    Raises:
        ValueError: If neither early stopping rows nor n_epochs are given.
    """
    early_stopping = stop_x is not None and stop_y is not None
    if not early_stopping and n_epochs is None:
        raise ValueError("give early stopping rows or a fixed n_epochs")
    settings = config["mlp"]
    torch.set_num_threads(config["num_threads"])
    set_seed(seed)

    network = build_network(train_x.shape[1], params)
    loss_function = nn.BCEWithLogitsLoss(pos_weight=pos_weight(train_y, params))
    optimiser = torch.optim.AdamW(
        network.parameters(), lr=params.learning_rate, weight_decay=params.weight_decay
    )
    generator = torch.Generator().manual_seed(seed)
    loader = DataLoader(
        RatioDataset(train_x, train_y),
        batch_size=settings["batch_size"],
        shuffle=True,
        generator=generator,
    )

    max_epochs = settings["max_epochs"] if early_stopping else n_epochs
    best_pr_auc = -np.inf
    best_epoch = 0
    best_state: dict[str, torch.Tensor] = {}
    for epoch in range(1, max_epochs + 1):
        network.train()
        batch_losses = []
        for features, labels in loader:
            optimiser.zero_grad()
            loss = loss_function(network(features).squeeze(1), labels)
            loss.backward()
            optimiser.step()
            batch_losses.append(loss.item())

        if not early_stopping:
            continue
        stop_logits = predict_logits(network, stop_x)
        pr_auc = average_precision_score(stop_y, stop_logits)
        if history is not None:
            # torch.tensor copies, so read only arrays from pandas are safe.
            stop_loss = loss_function(
                torch.tensor(stop_logits), torch.tensor(stop_y, dtype=torch.float32)
            )
            history.append(
                {
                    "epoch": epoch,
                    "train_loss": float(np.mean(batch_losses)),
                    "stop_loss": float(stop_loss),
                    "stop_pr_auc": float(pr_auc),
                }
            )
        if pr_auc > best_pr_auc:
            best_pr_auc, best_epoch = pr_auc, epoch
            best_state = {k: v.clone() for k, v in network.state_dict().items()}
        elif epoch - best_epoch >= settings["patience"]:
            break

    if not early_stopping:
        return network, n_epochs
    network.load_state_dict(best_state)
    return network, best_epoch


def make_scaler(scaler: str, seed: int) -> TransformerMixin:
    """Build an unfitted scaler for the preprocessed columns.

    Args:
        scaler: "standard" for StandardScaler, or "quantile" for a
            QuantileTransformer to a normal distribution.
        seed: Seed for the QuantileTransformer's subsample of rows.

    Returns:
        The unfitted scaler.

    Raises:
        ValueError: If scaler is not one of SCALERS.
    """
    if scaler == "standard":
        return StandardScaler()
    if scaler == "quantile":
        return QuantileTransformer(output_distribution="normal", random_state=seed)
    raise ValueError(f"scaler must be one of {SCALERS}, not {scaler!r}")


def fit_transformers(
    preprocessor: Preprocessor,
    x: pd.DataFrame,
    y: pd.Series,
    scaler: str = "standard",
    seed: int = 42,
) -> tuple[TransformerMixin, TransformerMixin]:
    """Fit a new preprocessor and a scaler on the given rows only.

    Args:
        preprocessor: Returns a new unfitted preprocessing transformer.
        x: Ratios of the rows to fit on.
        y: Their labels.
        scaler: One of SCALERS; StandardScaler by default.
        seed: Seed for the QuantileTransformer, normally the nominated seed.

    Returns:
        The fitted preprocessor and scaler.
    """
    transformer = preprocessor().fit(x, y)
    fitted_scaler = make_scaler(scaler, seed).fit(transformer.transform(x))
    return transformer, fitted_scaler


def transform(
    transformer: TransformerMixin, scaler: TransformerMixin, x: pd.DataFrame
) -> np.ndarray:
    """Apply a fitted preprocessor and scaler.

    Args:
        transformer: Fitted preprocessor from fit_transformers.
        scaler: Fitted scaler from fit_transformers.
        x: Ratios to transform.

    Returns:
        The preprocessed, scaled rows as a float32 array.
    """
    return scaler.transform(transformer.transform(x)).astype(np.float32)


def oof_mlp(
    stem: str,
    preprocessor: Preprocessor,
    params: MLPParams,
    config: dict[str, Any] | None = None,
    scaler: str = "standard",
    seed: int | None = None,
) -> tuple[pd.DataFrame, list[int]]:
    """Make the out of fold predictions of one MLP configuration.

    In each of the 15 folds from cv_folds, inner_split takes the early
    stopping rows from the fitting rows, the preprocessor and scaler are
    fitted on the rest, and the network trains with early stopping on the
    nominated seed. The scored fold is then scored with the best epoch.

    Args:
        stem: File name without extension, e.g. 5year.
        preprocessor: Returns a new unfitted preprocessing transformer.
        params: The configuration.
        config: Parsed project configuration. Read from config.yaml if None.
        scaler: One of SCALERS; StandardScaler by default.
        seed: Seed of the network only; the folds, inner splits and the
            QuantileTransformer always use the nominated seed. The nominated
            seed if None.

    Returns:
        The out of fold predictions in PREDICTION_COLUMNS, scorer mlp, with
        the logit as the score; and the best epoch of each fold, in fold
        order.
    """
    if config is None:
        config = load_config()
    nominated = config["seeds"]["nominated"]
    seed = nominated if seed is None else seed
    best_epochs: list[int] = []

    def fit_and_score(
        fit_x: pd.DataFrame, fit_y: pd.Series, score_x: pd.DataFrame
    ) -> np.ndarray:
        """Train on the fold's fitting rows; return logits of its scored rows."""
        train_ids, stop_ids = inner_split(fit_x.assign(**{LABEL: fit_y}), config)
        transformer, fitted_scaler = fit_transformers(
            preprocessor, fit_x.loc[train_ids], fit_y.loc[train_ids], scaler, nominated
        )
        network, best_epoch = train_network(
            transform(transformer, fitted_scaler, fit_x.loc[train_ids]),
            fit_y.loc[train_ids].to_numpy(),
            params,
            seed,
            config,
            stop_x=transform(transformer, fitted_scaler, fit_x.loc[stop_ids]),
            stop_y=fit_y.loc[stop_ids].to_numpy(),
        )
        best_epochs.append(best_epoch)
        return predict_logits(network, transform(transformer, fitted_scaler, score_x))

    predictions = oof_scores(stem, "mlp", fit_and_score, config)
    return predictions, best_epochs


def sample_configurations(config: dict[str, Any]) -> list[MLPParams]:
    """Draw the random search configurations from the space in config.yaml.

    Each setting is drawn independently with the nominated seed, so the same
    configurations come out on every run. Weight decay is drawn log
    uniformly between its two bounds.

    Args:
        config: Parsed project configuration, for mlp.search,
            mlp.n_configurations and the nominated seed.

    Returns:
        mlp.n_configurations configurations, in the order they were drawn.
    """
    space = config["mlp"]["search"]
    rng = np.random.default_rng(config["seeds"]["nominated"])
    low, high = np.log10(space["weight_decay"])
    configurations = []
    for _ in range(config["mlp"]["n_configurations"]):
        configurations.append(
            MLPParams(
                class_weighting=bool(rng.choice(space["class_weighting"])),
                n_layers=int(rng.choice(space["n_layers"])),
                width=int(rng.choice(space["width"])),
                dropout=float(rng.choice(space["dropout"])),
                learning_rate=float(rng.choice(space["learning_rate"])),
                weight_decay=float(10 ** rng.uniform(low, high)),
            )
        )
    return configurations


def search_mlp(
    stem: str,
    preprocessor: Preprocessor,
    config: dict[str, Any] | None = None,
    configurations: list[MLPParams] | None = None,
) -> tuple[MLPParams, pd.DataFrame, pd.DataFrame, int]:
    """Run the random search and choose the configuration with the best CV PR AUC.

    Every configuration is run on all 15 folds with oof_mlp. The one with the
    highest mean PR AUC over the folds (from cv_metrics) is chosen; on a tie
    the one drawn first is kept.

    Args:
        stem: File name without extension, e.g. 5year.
        preprocessor: Returns a new unfitted preprocessing transformer.
        config: Parsed project configuration. Read from config.yaml if None.
        configurations: Configurations to try. Drawn with
            sample_configurations if None.

    Returns:
        The chosen configuration; one row per configuration with its settings,
        mean and standard deviation of PR AUC and median best epoch; the out
        of fold predictions of the chosen configuration; and its median best
        epoch, the epoch count for the final refit.
    """
    if config is None:
        config = load_config()
    if configurations is None:
        configurations = sample_configurations(config)

    rows = []
    predictions = {}
    for number, params in enumerate(configurations):
        predictions[number], best_epochs = oof_mlp(stem, preprocessor, params, config)
        metrics = cv_metrics(predictions[number])
        rows.append(
            {
                "configuration": number,
                **asdict(params),
                "mean_pr_auc": metrics["mean"]["pr_auc"],
                "std_pr_auc": metrics["std"]["pr_auc"],
                "median_best_epoch": median_epoch(best_epochs),
            }
        )
        logger.info(
            "%s mlp configuration %d: mean PR AUC %.4f",
            stem,
            number,
            metrics["mean"]["pr_auc"],
        )

    results = pd.DataFrame(rows)
    # idxmax returns the first highest value, so a tie keeps the earlier draw.
    best = int(results["mean_pr_auc"].idxmax())
    logger.info("%s mlp: chose configuration %d", stem, best)
    return (
        configurations[best],
        results,
        predictions[best],
        int(results.loc[best, "median_best_epoch"]),
    )


def median_epoch(best_epochs: list[int]) -> int:
    """Return the median best epoch, rounded to a whole epoch.

    Args:
        best_epochs: Best epoch of each fold.

    Returns:
        The median, rounded half to even by Python's round, and at least 1.
    """
    return max(1, round(float(np.median(best_epochs))))


@dataclass
class FittedMLP:
    """A final MLP with the preprocessor and scaler it was trained behind."""

    transformer: TransformerMixin
    scaler: TransformerMixin
    network: nn.Sequential

    def score(self, x: pd.DataFrame) -> np.ndarray:
        """Return the logit risk score of each row of raw ratios.

        Used by evaluate.run_test and explain.run_shap; it never reads the
        test indices and needs no labels.

        Args:
            x: Raw ratios, Attr1 to Attr64.

        Returns:
            One logit per row; higher means more likely bankrupt.
        """
        return predict_logits(self.network, transform(self.transformer, self.scaler, x))


def fit_final_models(
    training: pd.DataFrame,
    preprocessor: Preprocessor,
    params: MLPParams,
    n_epochs: int,
    features: list[str],
    config: dict[str, Any] | None = None,
    scaler: str = "standard",
    seeds: Sequence[int] | None = None,
) -> dict[int, FittedMLP]:
    """Refit the chosen configuration on all training rows, once per seed.

    The preprocessor and scaler are fitted once on all training rows; each
    network then trains for exactly n_epochs (the median best epoch from CV)
    on a seed from seeds.models. The seed 42 model drives every headline
    result; the others are stability evidence only.

    Args:
        training: All training rows of one file, from load_training_set.
        preprocessor: Returns a new unfitted preprocessing transformer.
        params: The chosen configuration.
        n_epochs: Epochs to train each network for.
        features: Ratio columns to use, normally FEATURES from load.py.
        config: Parsed project configuration. Read from config.yaml if None.
        scaler: One of SCALERS; StandardScaler by default.
        seeds: Seeds to train on. seeds.models from config.yaml if None.

    Returns:
        One FittedMLP per seed, keyed by seed.
    """
    if config is None:
        config = load_config()
    if seeds is None:
        seeds = config["seeds"]["models"]
    x, y = training[features], training[LABEL]
    transformer, fitted_scaler = fit_transformers(
        preprocessor, x, y, scaler, config["seeds"]["nominated"]
    )
    train_x = transform(transformer, fitted_scaler, x)
    models = {}
    for seed in seeds:
        network, _ = train_network(
            train_x, y.to_numpy(), params, seed, config, n_epochs=n_epochs
        )
        models[seed] = FittedMLP(transformer, fitted_scaler, network)
    return models


def metrics_path(name: str, config: dict[str, Any]) -> Path:
    """Locate a JSON file in the metrics folder.

    Args:
        name: File name without extension, e.g. 5year_mlp_frozen.
        config: Parsed project configuration.

    Returns:
        The path of the file, which may not exist yet.
    """
    return REPO_ROOT / config["paths"]["metrics_dir"] / f"{name}.json"


def model_path(stem: str, seed: int, config: dict[str, Any]) -> Path:
    """Locate the saved model of one file and seed.

    Args:
        stem: File name without extension, e.g. 5year.
        seed: Seed the network was trained with.
        config: Parsed project configuration.

    Returns:
        The path of the joblib file, which may not exist yet:
        evaluate.frozen_model_path ({stem}_mlp.joblib) for the nominated
        seed, which evaluate.py and explain.py load, and
        {stem}_mlp_seed{seed}.joblib for the other seeds.
    """
    if seed == config["seeds"]["nominated"]:
        return frozen_model_path(stem, SCORER, config)
    return REPO_ROOT / config["paths"]["models_dir"] / f"{stem}_mlp_seed{seed}.joblib"


def run_search(
    stem: str,
    preprocessor: Preprocessor = make_preprocessor,
    config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Tune on one file, choose the scaler, save the predictions and freeze.

    Runs search_mlp with StandardScaler and saves its table to
    <stem>_mlp_search.json. The winning configuration is then run again on
    the same folds with the QuantileTransformer, and the scaler with the
    higher mean PR AUC is kept; on a tie StandardScaler stays. The out of
    fold predictions of the kept scaler are saved, its cross validation
    metrics go to <stem>_mlp_cv.json, and its median best epoch becomes the
    fixed epoch count of every later refit.

    Args:
        stem: File name without extension, e.g. 5year.
        preprocessor: Returns a new unfitted preprocessing transformer.
        config: Parsed project configuration. Read from config.yaml if None.

    Returns:
        The frozen configuration: stem, params, scaler, n_epochs, the best
        epoch of each fold, the mean PR AUC of each scaler and the mean PR
        AUC kept. Also written to <stem>_mlp_frozen.json.
    """
    if config is None:
        config = load_config()
    params, table, _, _ = search_mlp(stem, preprocessor, config)
    write_metrics_json(
        {"results": table.to_dict(orient="records")}, f"{stem}_mlp_search", config
    )
    best = int(table["mean_pr_auc"].idxmax())

    quantile_predictions, quantile_best_epochs = oof_mlp(
        stem, preprocessor, params, config, scaler="quantile"
    )
    scaler_pr_auc = {
        "standard": float(table.loc[best, "mean_pr_auc"]),
        "quantile": cv_metrics(quantile_predictions)["mean"]["pr_auc"],
    }
    if scaler_pr_auc["quantile"] > scaler_pr_auc["standard"]:
        scaler = "quantile"
        predictions, best_epochs = quantile_predictions, quantile_best_epochs
    else:
        scaler = "standard"
        # search_mlp keeps only the median best epoch; this rerun (identical,
        # as the seed is fixed) records the best epoch of each fold.
        predictions, best_epochs = oof_mlp(stem, preprocessor, params, config)
    n_epochs = median_epoch(best_epochs)
    save_oof_predictions(predictions, stem, config)
    summary = cv_metrics(predictions)
    write_metrics_json(summary, f"{stem}_mlp_cv", config)

    frozen = {
        "stem": stem,
        "configuration": best,
        "params": asdict(params),
        "scaler": scaler,
        "n_epochs": n_epochs,
        "best_epoch_per_fold": best_epochs,
        "scaler_mean_pr_auc": scaler_pr_auc,
        "mean_pr_auc": summary["mean"]["pr_auc"],
        "mean_roc_auc": summary["mean"]["roc_auc"],
    }
    write_metrics_json(frozen, f"{stem}_mlp_frozen", config)
    logger.info(
        "%s: froze configuration %d with the %s scaler and %d epochs, mean PR AUC "
        "%.4f (standard %.4f, quantile %.4f)",
        stem,
        best,
        scaler,
        n_epochs,
        frozen["mean_pr_auc"],
        scaler_pr_auc["standard"],
        scaler_pr_auc["quantile"],
    )
    return frozen


def load_frozen(stem: str, config: dict[str, Any] | None = None) -> dict[str, Any]:
    """Read the frozen configuration written by run_search.

    Args:
        stem: File name of the file it was tuned on, e.g. 5year.
        config: Parsed project configuration. Read from config.yaml if None.

    Returns:
        The frozen configuration, with params, scaler and n_epochs.

    Raises:
        FileNotFoundError: If the search has not been run yet.
    """
    if config is None:
        config = load_config()
    path = metrics_path(f"{stem}_mlp_frozen", config)
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found; run python -m src.mlp_model search first"
        )
    return json.loads(path.read_text(encoding="utf-8"))


def fit_final(
    stem: str,
    frozen: dict[str, Any],
    seeds: Sequence[int],
    preprocessor: Preprocessor = make_preprocessor,
    config: dict[str, Any] | None = None,
) -> list[Path]:
    """Refit the frozen configuration on a whole training set and save it.

    The preprocessor and scaler are fitted on every training row of the
    file and each network trains for exactly n_epochs, with no early
    stopping. The test rows are not read.

    Args:
        stem: File name without extension, e.g. 5year, whose training rows
            are used.
        frozen: The frozen configuration from run_search or load_frozen.
        seeds: Seeds to train and save.
        preprocessor: Returns a new unfitted preprocessing transformer.
        config: Parsed project configuration. Read from config.yaml if None.

    Returns:
        The joblib files (model_path) holding each FittedMLP, in seed order.
    """
    if config is None:
        config = load_config()
    training = load_training_set(stem, config)
    models = fit_final_models(
        training,
        preprocessor,
        MLPParams(**frozen["params"]),
        frozen["n_epochs"],
        FEATURES,
        config,
        scaler=frozen["scaler"],
        seeds=seeds,
    )
    paths = []
    for seed, model in models.items():
        path = model_path(stem, seed, config)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(model, path)
        paths.append(path)
        logger.info(
            "%s seed %d: fitted on %d rows for %d epochs, saved %s",
            stem,
            seed,
            len(training),
            frozen["n_epochs"],
            path.name,
        )
    return paths


def training_curves(
    stem: str,
    preprocessor: Preprocessor = make_preprocessor,
    config: dict[str, Any] | None = None,
) -> list[Path]:
    """Record and plot the training curves of the frozen configuration.

    The training rows are split once with inner_split (85% to train on,
    15% for early stopping), the preprocessor and frozen scaler are fitted
    on the 85%, and the network trains with the nominated seed and early
    stopping, recording the training loss and the loss and PR AUC on the
    early stopping rows at every epoch. A diagnostic of training data only:
    nothing frozen is changed.

    Args:
        stem: File name without extension, e.g. 5year.
        preprocessor: Returns a new unfitted preprocessing transformer.
        config: Parsed project configuration. Read from config.yaml if None.

    Returns:
        <stem>_mlp_training_curves.json in the metrics folder and the
        appendix figure appendix_mlp_training_curves_<stem>.png.
    """
    if config is None:
        config = load_config()
    frozen = load_frozen(stem, config)
    training = load_training_set(stem, config)
    x, y = training[FEATURES], training[LABEL]
    train_ids, stop_ids = inner_split(training, config)
    seed = config["seeds"]["nominated"]
    transformer, fitted_scaler = fit_transformers(
        preprocessor, x.loc[train_ids], y.loc[train_ids], frozen["scaler"], seed
    )
    history: list[dict[str, float]] = []
    _, best_epoch = train_network(
        transform(transformer, fitted_scaler, x.loc[train_ids]),
        y.loc[train_ids].to_numpy(),
        MLPParams(**frozen["params"]),
        seed,
        config,
        stop_x=transform(transformer, fitted_scaler, x.loc[stop_ids]),
        stop_y=y.loc[stop_ids].to_numpy(),
        history=history,
    )
    summary = {
        "stem": stem,
        "scaler": frozen["scaler"],
        "best_epoch": best_epoch,
        "frozen_n_epochs": frozen["n_epochs"],
        "history": history,
    }
    paths = [write_metrics_json(summary, f"{stem}_mlp_training_curves", config)]
    figure = training_curves_figure(
        history,
        best_epoch,
        frozen["n_epochs"],
        f"MLP training curves, {stem} training rows (85% train, 15% stopping)",
    )
    paths.append(save_figure(figure, f"appendix_mlp_training_curves_{stem}", config))
    return paths


def main(argv: Sequence[str] | None = None) -> None:
    """Run one of the commands described in the module docstring.

    Args:
        argv: Command line arguments. Read from sys.argv if None.
    """
    parser = argparse.ArgumentParser(description="PyTorch MLP, Model 2.")
    parser.add_argument(
        "command", choices=["search", "final", "e2", "stability", "curves"]
    )
    arguments = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    # cv_folds and load_file log every fold and file; keep the output readable.
    for noisy in ("src.split", "src.load"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    config = load_config()
    if arguments.command == "search":
        run_search(MAIN_STEM, config=config)
    elif arguments.command == "final":
        frozen = load_frozen(MAIN_STEM, config)
        fit_final(MAIN_STEM, frozen, config["seeds"]["models"], config=config)
    elif arguments.command == "stability":
        frozen = load_frozen(MAIN_STEM, config)
        params = MLPParams(**frozen["params"])
        oof_seed_stability(
            MAIN_STEM,
            SCORER,
            lambda seed: oof_mlp(
                MAIN_STEM,
                make_preprocessor,
                params,
                config,
                scaler=frozen["scaler"],
                seed=seed,
            )[0],
            config,
        )
    elif arguments.command == "curves":
        training_curves(MAIN_STEM, config=config)
    else:
        frozen = load_frozen(MAIN_STEM, config)
        for stem in config["raw_counts"]:
            if stem != MAIN_STEM:
                fit_final(stem, frozen, [config["seeds"]["nominated"]], config=config)


if __name__ == "__main__":
    # Run through the imported module, so saved models pickle as
    # src.mlp_model.FittedMLP rather than __main__.FittedMLP and load in
    # evaluate.py and explain.py.
    from src import mlp_model

    mlp_model.main()
