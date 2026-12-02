"""Exploratory data analysis: class balance, missing and infinite ratios, skew.

Figure 1 of the report has two panels: the bankrupt share of each of the five
files after duplicate removal, and the share of missing values (including
infinite values, which the preprocessor turns into missing) of every ratio in
the 5year training rows.

Three appendix figures use the 5year training rows after the preprocessor's
imputation and winsorising (fitted on those rows): the absolute Spearman
correlation of the 64 ratios, with the ratios the correlation filter drops
marked; the five Altman inputs by class; and the skew of every ratio before
and after winsorising, which motivates the MLP's scaler choice.

Class balance is counted on whole files, which only needs the labels. Every
statistic about the ratios themselves uses the training rows from
load_training_set, so the test rows are never looked at; the test indices
are not read.

Run from notebooks/01_eda.ipynb, which calls run_eda.

Owner: Cameron.
"""

import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from src.config import load_config
from src.evaluate import write_metrics_json
from src.figures import save_figure
from src.load import FEATURES, LABEL, load_file
from src.preprocess import (
    ALTMAN_INPUTS,
    MAX_ABS_SPEARMAN,
    MISSING_SHARE,
    infinite_to_missing,
    make_preprocessor,
)
from src.split import load_training_set

# The file of the main experiment, profiled ratio by ratio.
MAIN_STEM: str = "5year"


def class_balance(config: dict[str, Any] | None = None) -> pd.DataFrame:
    """Count statements and bankruptcies in every file, before and after deduplication.

    Args:
        config: Parsed project configuration. Read from config.yaml if None.

    Returns:
        One row per file, indexed by stem: published raw rows and bankrupt
        counts, rows and bankrupt counts after duplicate removal, duplicates
        removed, bankrupt share, and training rows and bankrupt counts.
    """
    if config is None:
        config = load_config()
    rows = {}
    for stem, raw in config["raw_counts"].items():
        frame = load_file(stem, config)
        training = load_training_set(stem, config)
        rows[stem] = {
            "raw_rows": raw["rows"],
            "raw_bankrupt": raw["bankrupt"],
            "rows": len(frame),
            "bankrupt": int(frame[LABEL].sum()),
            "duplicates_removed": raw["rows"] - len(frame),
            "bankrupt_share": float(frame[LABEL].mean()),
            "training_rows": len(training),
            "training_bankrupt": int(training[LABEL].sum()),
        }
    return pd.DataFrame.from_dict(rows, orient="index")


def ratio_profile(stem: str, config: dict[str, Any] | None = None) -> pd.DataFrame:
    """Describe every ratio on the training rows of one file.

    Args:
        stem: File name without extension, e.g. 5year.
        config: Parsed project configuration. Read from config.yaml if None.

    Returns:
        One row per ratio, Attr1 to Attr64: the share of missing values, the
        number of infinite values, the share missing once infinite values are
        counted as missing (as the preprocessor does), whether that share is
        above the preprocessor's indicator threshold, the skew of the finite
        values, and whether the ratio is an Altman input.
    """
    if config is None:
        config = load_config()
    ratios = load_training_set(stem, config)[FEATURES]
    infinite = np.isinf(ratios)
    finite = ratios.where(~infinite)
    profile = pd.DataFrame(
        {
            "missing_share": ratios.isna().mean(),
            "infinite_count": infinite.sum(),
            "missing_or_infinite_share": finite.isna().mean(),
            "skew": finite.skew(),
        }
    )
    profile["indicator_added"] = profile["missing_or_infinite_share"] > MISSING_SHARE
    profile["altman_input"] = profile.index.isin(ALTMAN_INPUTS)
    return profile


def figure_one(balance: pd.DataFrame, profile: pd.DataFrame, stem: str) -> Figure:
    """Draw Figure 1: bankrupt share by file and missing share by ratio.

    Args:
        balance: Output of class_balance.
        profile: Output of ratio_profile for stem.
        stem: The file profiled in the second panel.

    Returns:
        The figure, for the caller to save or show.
    """
    figure, (left, right) = plt.subplots(
        1, 2, figsize=(11, 4), gridspec_kw={"width_ratios": [1.4, 3]}
    )
    # Files in horizon order, 1 year ahead (5year) to 5 years ahead (1year).
    ordered = balance.sort_index(ascending=False)
    bars = left.bar(ordered.index, 100 * ordered["bankrupt_share"], color="tab:red")
    for bar, (_, row) in zip(bars, ordered.iterrows()):
        left.annotate(
            f"{int(row['bankrupt'])}\nof {int(row['rows']):,}",
            (bar.get_x() + bar.get_width() / 2, bar.get_height()),
            ha="center",
            va="bottom",
            fontsize=7,
        )
    left.set_ylim(0, 100 * ordered["bankrupt_share"].max() * 1.25)
    left.set_ylabel("Bankrupt statements (%)")
    left.set_xlabel("File (5year = 1 year horizon)")
    left.set_title("Class balance after duplicate removal")

    shares = profile["missing_or_infinite_share"].sort_values(ascending=False)
    colours = ["tab:orange" if r in ALTMAN_INPUTS else "tab:blue" for r in shares.index]
    right.bar(range(len(shares)), 100 * shares.to_numpy(), color=colours)
    right.axhline(
        100 * MISSING_SHARE,
        color="grey",
        linestyle="--",
        label=f"Indicator threshold ({MISSING_SHARE:.0%})",
    )
    right.set_xticks(range(len(shares)))
    right.set_xticklabels(
        [name.removeprefix("Attr") for name in shares.index], rotation=90, fontsize=6
    )
    right.set_xlabel("Ratio (Attr number; Altman inputs in orange)")
    right.set_ylabel("Missing or infinite (%)")
    right.set_title(f"Missing values by ratio, {stem} training rows")
    right.legend()
    figure.tight_layout()
    return figure


def winsorised_training_ratios(
    stem: str, config: dict[str, Any] | None = None
) -> tuple[pd.DataFrame, pd.Series, list[str]]:
    """Impute and winsorise all 64 ratios of the training rows, as the filter sees them.

    Args:
        stem: File name without extension, e.g. 5year.
        config: Parsed project configuration. Read from config.yaml if None.

    Returns:
        The imputed and winsorised training ratios (all 64 columns), their
        labels, and the ratios the correlation filter drops; all from a
        preprocessor fitted on these training rows.
    """
    if config is None:
        config = load_config()
    training = load_training_set(stem, config)
    ratios = training[FEATURES]
    fitted = make_preprocessor().fit(ratios)
    winsorised = (
        infinite_to_missing(ratios)
        .fillna(fitted.medians_)
        .clip(fitted.lower_, fitted.upper_, axis=1)
    )
    dropped = [name for name in FEATURES if name not in fitted.kept_]
    return winsorised, training[LABEL], dropped


def correlation_figure(winsorised: pd.DataFrame, dropped: list[str]) -> Figure:
    """Draw the absolute Spearman correlation of the ratios (appendix).

    Args:
        winsorised: Output of winsorised_training_ratios.
        dropped: Ratios the correlation filter drops, labelled in red.

    Returns:
        The figure.
    """
    correlation = winsorised.corr(method="spearman").abs()
    figure, axes = plt.subplots(figsize=(9, 8))
    image = axes.imshow(correlation.to_numpy(), cmap="viridis", vmin=0, vmax=1)
    names = [name.removeprefix("Attr") for name in correlation.columns]
    axes.set_xticks(range(len(names)), names, rotation=90, fontsize=5)
    axes.set_yticks(range(len(names)), names, fontsize=5)
    for labels in (axes.get_xticklabels(), axes.get_yticklabels()):
        for label, name in zip(labels, correlation.columns):
            if name in dropped:
                label.set_color("tab:red")
    figure.colorbar(image, ax=axes, label="Absolute Spearman correlation")
    axes.set_title(
        f"Ratio correlations, 5year training rows (dropped by the "
        f"{MAX_ABS_SPEARMAN} filter in red)"
    )
    figure.tight_layout()
    return figure


def altman_by_class_figure(winsorised: pd.DataFrame, labels: pd.Series) -> Figure:
    """Draw the five Altman inputs by class after winsorising (appendix).

    Args:
        winsorised: Output of winsorised_training_ratios.
        labels: Class labels of the same rows, 1 = bankrupt.

    Returns:
        The figure, one box plot per input.
    """
    figure, axes = plt.subplots(1, len(ALTMAN_INPUTS), figsize=(12, 3.5))
    names = {
        "Attr3": "working capital / TA",
        "Attr6": "retained earnings / TA",
        "Attr7": "EBIT / TA",
        "Attr8": "book equity / TL",
        "Attr9": "sales / TA",
    }
    for ax, ratio in zip(axes, ALTMAN_INPUTS):
        groups = [winsorised.loc[labels == value, ratio] for value in (0, 1)]
        ax.boxplot(groups, showfliers=False)
        ax.set_xticks([1, 2], ["Survived", "Bankrupt"])
        ax.set_title(f"{ratio}: {names[ratio]}", fontsize=9)
    figure.suptitle(
        "Altman Z' inputs by class, 5year training rows after winsorising "
        "(TA total assets, TL total liabilities; outliers not drawn)"
    )
    figure.tight_layout()
    return figure


def skew_figure(raw_skew: pd.Series, winsorised_skew: pd.Series) -> Figure:
    """Draw the absolute skew of every ratio before and after winsorising.

    Args:
        raw_skew: Skew of the finite training values of each ratio.
        winsorised_skew: Skew after imputation and winsorising.

    Returns:
        The figure, ratios sorted by raw skew, on a log scale.
    """
    order = raw_skew.abs().sort_values(ascending=False).index
    figure, axes = plt.subplots(figsize=(11, 4))
    positions = np.arange(len(order))
    axes.bar(positions, raw_skew.abs()[order], color="tab:grey", label="Raw")
    axes.bar(
        positions,
        winsorised_skew.abs()[order],
        color="tab:blue",
        width=0.5,
        label="After winsorising",
    )
    axes.axhline(1, color="black", linestyle=":", label="|skew| = 1")
    axes.set_yscale("log")
    # Headroom above the raw bars keeps the legend clear of them.
    axes.set_ylim(top=raw_skew.abs().max() * 30)
    axes.set_xticks(
        positions,
        [name.removeprefix("Attr") for name in order],
        rotation=90,
        fontsize=6,
    )
    axes.set_xlabel("Ratio (Attr number)")
    axes.set_ylabel("Absolute skew")
    axes.set_title("Skew of each ratio, 5year training rows")
    axes.legend()
    figure.tight_layout()
    return figure


def run_eda(config: dict[str, Any] | None = None) -> list[Path]:
    """Compute the EDA tables, save them as JSON and save every EDA figure.

    Args:
        config: Parsed project configuration. Read from config.yaml if None.

    Returns:
        The summary JSON (results/metrics/eda_summary.json), Figure 1
        (results/figures/figure1_class_balance_missingness.png) and the three
        appendix figures (appendix_correlation_5year.png,
        appendix_altman_by_class_5year.png, appendix_skew_5year.png).
    """
    if config is None:
        config = load_config()
    balance = class_balance(config)
    profile = ratio_profile(MAIN_STEM, config)
    winsorised, labels, dropped = winsorised_training_ratios(MAIN_STEM, config)
    profile["skew_winsorised"] = winsorised.skew()
    correlation = winsorised.corr(method="spearman").abs().to_numpy()
    upper = correlation[np.triu_indices_from(correlation, k=1)]
    altman_medians = {
        ratio: {
            "survived": float(winsorised.loc[labels == 0, ratio].median()),
            "bankrupt": float(winsorised.loc[labels == 1, ratio].median()),
        }
        for ratio in ALTMAN_INPUTS
    }
    summary = {
        # to_json turns NumPy types into plain JSON ones.
        "class_balance": json.loads(balance.to_json(orient="index")),
        "ratio_profile_stem": MAIN_STEM,
        "ratio_profile": json.loads(profile.to_json(orient="index")),
        "ratios_with_indicator": int(profile["indicator_added"].sum()),
        "ratios_with_infinite_values": int((profile["infinite_count"] > 0).sum()),
        "pairs_above_correlation_threshold": int((upper > MAX_ABS_SPEARMAN).sum()),
        "dropped_by_correlation_filter": dropped,
        "median_abs_skew_raw": float(profile["skew"].abs().median()),
        "median_abs_skew_winsorised": float(profile["skew_winsorised"].abs().median()),
        "ratios_abs_skew_above_1_winsorised": int(
            (profile["skew_winsorised"].abs() > 1).sum()
        ),
        "altman_medians_by_class": altman_medians,
    }
    paths = [write_metrics_json(summary, "eda_summary", config)]
    figures = {
        "figure1_class_balance_missingness": figure_one(balance, profile, MAIN_STEM),
        f"appendix_correlation_{MAIN_STEM}": correlation_figure(winsorised, dropped),
        f"appendix_altman_by_class_{MAIN_STEM}": altman_by_class_figure(
            winsorised, labels
        ),
        f"appendix_skew_{MAIN_STEM}": skew_figure(
            profile["skew"], profile["skew_winsorised"]
        ),
    }
    paths += [save_figure(figure, name, config) for name, figure in figures.items()]
    return paths
