"""SHAP explanations for the frozen XGBoost and MLP models.

Runs on training data only, after the model freeze, and compares the main
drivers with the five Altman inputs (Figure 4, plan Sections 4 and 8).

Both models are explained with the model agnostic permutation explainer of
shap on the raw ratios Attr1 to Attr64, through each model's score method, so
XGBoost and the MLP are explained on the same 64 inputs whatever their
preprocessing keeps or drops. The background rows and the explained rows are
disjoint samples of the training rows, drawn with the nominated seed; the
sizes and the evaluation budget come from shap in config.yaml.

SHAP values are in the units of each model's score, so the two models are
compared by the ranks of their drivers, not by the size of their values.

Owner: Abdalla.
"""

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from matplotlib.figure import Figure
from matplotlib.patches import Patch

from src.baselines import ALTMAN_INPUTS
from src.config import load_config
from src.evaluate import Scorer, write_metrics_json
from src.figures import save_figure
from src.load import FEATURES
from src.split import load_training_set

# Figure 4 shows the top 10 drivers of each model (plan Section 8).
TOP_N: int = 10
ALTMAN_COLOUR: str = "tab:red"
OTHER_COLOUR: str = "tab:grey"


def sample_rows(
    training: pd.DataFrame, config: dict[str, Any]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Draw the background rows and the explained rows from the training rows.

    One permutation of the training rows, seeded with the nominated seed, is
    cut into the background rows followed by the explained rows, so the two
    samples never share a row.

    Args:
        training: Training rows of one file, from load_training_set.
        config: Parsed project configuration, for seeds.nominated,
            shap.n_background and shap.n_explain.

    Returns:
        The background rows and the explained rows, ratios Attr1 to Attr64
        only, each keeping its row_id index.

    Raises:
        ValueError: If the training rows are fewer than the two samples need.
    """
    n_background = config["shap"]["n_background"]
    n_explain = config["shap"]["n_explain"]
    if n_background + n_explain > len(training):
        raise ValueError(
            f"{n_background} background and {n_explain} explained rows need "
            f"more than the {len(training)} training rows"
        )
    order = np.random.default_rng(config["seeds"]["nominated"]).permutation(
        len(training)
    )
    ratios = training[FEATURES]
    background = ratios.iloc[order[:n_background]]
    explained = ratios.iloc[order[n_background : n_background + n_explain]]
    return background, explained


def explain_model(
    model: Scorer, training: pd.DataFrame, config: dict[str, Any] | None = None
) -> pd.DataFrame:
    """Compute SHAP values of a fitted model on a sample of training rows.

    Uses shap's permutation explainer with an independent masker on the
    background rows: a hidden ratio takes its value from a background row.
    Each explained row gets shap.max_evals model evaluations, which shap
    spends as max_evals // (2 * 64 + 1) forward and backward passes through
    random orderings of the ratios. Every row the model is shown is built
    from training rows only.

    Args:
        model: A frozen model whose score method takes raw ratios, such as
            FittedMLP or the XGBoost model.
        training: Training rows of one file, from load_training_set. Never
            pass test rows.
        config: Parsed project configuration. Read from config.yaml if None.

    Returns:
        One row of SHAP values per explained row, indexed by row_id, with
        the columns Attr1 to Attr64, in the units of the model's score.
    """
    if config is None:
        config = load_config()
    background, explained = sample_rows(training, config)

    def score(x: np.ndarray) -> np.ndarray:
        """Score masked rows, which shap passes as a bare array."""
        return model.score(pd.DataFrame(x, columns=FEATURES))

    explainer = shap.PermutationExplainer(
        score,
        shap.maskers.Independent(background.to_numpy(), max_samples=len(background)),
        feature_names=FEATURES,
        seed=config["seeds"]["nominated"],
    )
    explanation = explainer(
        explained.to_numpy(), max_evals=config["shap"]["max_evals"], silent=True
    )
    return pd.DataFrame(explanation.values, index=explained.index, columns=FEATURES)


def driver_table(shap_values: pd.DataFrame) -> pd.DataFrame:
    """Rank the ratios by mean absolute SHAP value.

    Args:
        shap_values: SHAP values from explain_model, one column per ratio.

    Returns:
        One row per ratio with the columns ratio, mean_abs_shap, rank (1 is
        the main driver) and altman (True for the five Altman inputs).
        Ratios with equal values keep their column order.
    """
    mean_abs = shap_values.abs().mean().sort_values(ascending=False, kind="stable")
    return pd.DataFrame(
        {
            "ratio": mean_abs.index,
            "mean_abs_shap": mean_abs.to_numpy(),
            "rank": np.arange(1, len(mean_abs) + 1),
            "altman": mean_abs.index.isin(ALTMAN_INPUTS),
        }
    )


def altman_ranks(table: pd.DataFrame) -> dict[str, int]:
    """Look up the rank of each Altman input in a driver table.

    Args:
        table: A driver table from driver_table.

    Returns:
        The rank of each of the five Altman inputs, in ALTMAN_INPUTS order.
    """
    ranks = table.set_index("ratio")["rank"]
    return {ratio: int(ranks[ratio]) for ratio in ALTMAN_INPUTS}


def shap_figure(tables: dict[str, pd.DataFrame]) -> Figure:
    """Draw Figure 4: the top 10 drivers of each model side by side.

    Args:
        tables: Driver table of each model, keyed by model name, e.g.
            xgboost and mlp.

    Returns:
        The figure, one panel per model with the main driver at the top and
        the Altman inputs highlighted. Each panel has its own axis, since
        SHAP values are in the units of each model's score.
    """
    figure, axes = plt.subplots(
        1, len(tables), figsize=(5 * len(tables), 4.5), squeeze=False
    )
    for panel, (name, table) in zip(axes[0], tables.items()):
        top = table.head(TOP_N).iloc[::-1]
        colours = [ALTMAN_COLOUR if flag else OTHER_COLOUR for flag in top["altman"]]
        panel.barh(top["ratio"], top["mean_abs_shap"], color=colours)
        panel.set_xlabel("Mean |SHAP value| (model score units)")
        panel.set_title(name)
    figure.legend(
        handles=[
            Patch(color=ALTMAN_COLOUR, label="Altman Z' input"),
            Patch(color=OTHER_COLOUR, label="Other ratio"),
        ],
        loc="lower center",
        ncol=2,
    )
    figure.tight_layout(rect=(0, 0.07, 1, 1))
    return figure


def run_shap(
    stem: str, models: dict[str, Scorer], config: dict[str, Any] | None = None
) -> list[Path]:
    """Explain each frozen model on the training rows of one file.

    Call only after the model freeze, with the seed 42 final models. Writes
    one driver table per model as results/metrics/{stem}_{model}_shap.json
    and Figure 4 as results/figures/figure4_shap_drivers_{stem}.png.

    Args:
        stem: File name without extension, e.g. 5year.
        models: Frozen models keyed by name, e.g. xgboost and mlp.
        config: Parsed project configuration. Read from config.yaml if None.

    Returns:
        The files written: one JSON per model, then the figure.
    """
    if config is None:
        config = load_config()
    training = load_training_set(stem, config)
    tables = {}
    paths = []
    for name, model in models.items():
        table = driver_table(explain_model(model, training, config))
        tables[name] = table
        metrics = {
            "stem": stem,
            "model": name,
            "seed": config["seeds"]["nominated"],
            "n_background": config["shap"]["n_background"],
            "n_explain": config["shap"]["n_explain"],
            "max_evals": config["shap"]["max_evals"],
            "altman_ranks": altman_ranks(table),
            "drivers": table.to_dict(orient="records"),
        }
        paths.append(write_metrics_json(metrics, f"{stem}_{name}_shap", config))
    paths.append(
        save_figure(shap_figure(tables), f"figure4_shap_drivers_{stem}", config)
    )
    return paths
