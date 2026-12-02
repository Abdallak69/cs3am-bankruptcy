"""Exploratory data analysis: class balance, missing and infinite ratios, skew.

Figure 1 of the report has two panels: the bankrupt share of each of the five
files after duplicate removal, and the share of missing values (including
infinite values, which the preprocessor turns into missing) of every ratio in
the 5year training rows.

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
from src.preprocess import ALTMAN_INPUTS, MISSING_SHARE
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


def run_eda(config: dict[str, Any] | None = None) -> list[Path]:
    """Compute the EDA tables, save them as JSON and save Figure 1.

    Args:
        config: Parsed project configuration. Read from config.yaml if None.

    Returns:
        The summary JSON (results/metrics/eda_summary.json) and Figure 1
        (results/figures/figure1_class_balance_missingness.png).
    """
    if config is None:
        config = load_config()
    balance = class_balance(config)
    profile = ratio_profile(MAIN_STEM, config)
    summary = {
        # to_json turns NumPy types into plain JSON ones.
        "class_balance": json.loads(balance.to_json(orient="index")),
        "ratio_profile_stem": MAIN_STEM,
        "ratio_profile": json.loads(profile.to_json(orient="index")),
        "ratios_with_indicator": int(profile["indicator_added"].sum()),
        "ratios_with_infinite_values": int((profile["infinite_count"] > 0).sum()),
    }
    json_path = write_metrics_json(summary, "eda_summary", config)
    figure = figure_one(balance, profile, MAIN_STEM)
    figure_path = save_figure(figure, "figure1_class_balance_missingness", config)
    return [json_path, figure_path]
