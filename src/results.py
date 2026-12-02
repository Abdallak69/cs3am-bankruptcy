"""Section 8 tables, Figures 2 and 3 and the appendix tables of the report.

Everything here is read from results/: the output of the single test run
(results/test/metrics.json and the test prediction CSVs written once by
evaluate.run_test), the out of fold cost thresholds, the calibration summary,
the five seed stability summaries and the frozen configurations. Nothing is
scored or fitted and the test indices are not read, so a clean rerun of
notebooks/03_results.ipynb reproduces every number from the committed files.

run_results writes the tables to results/metrics/results_tables.json, the two
figures to results/figures/ and a checklist of headline numbers for the
report authors to results/REPORT_NUMBERS.md.

Owner: Abdalla.
"""

import json
from pathlib import Path
from typing import Any

import pandas as pd

from src.config import REPO_ROOT, load_config
from src.evaluate import (
    H3_STEM,
    MAIN_STEM,
    MODELS,
    SCORERS,
    load_thresholds,
    run_output_dir,
    write_metrics_json,
)
from src.figures import cost_figure, precision_recall_figure, save_figure

FIGURE_TWO: str = "figure2_pr_curves_5year"
FIGURE_THREE: str = "figure3_expected_cost_5year"
FIGURE_FOUR: str = "figure4_shap_drivers_5year"
RELIABILITY: str = "reliability_5year"


def load_test_output(
    config: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], dict[str, pd.DataFrame]]:
    """Read the saved output of the single test run.

    Args:
        config: Parsed project configuration. Read from config.yaml if None.

    Returns:
        The test metrics (e1, e2 and h3) and the test predictions of each
        file, in TEST_PREDICTION_COLUMNS.

    Raises:
        FileNotFoundError: If the test run has not been made.
    """
    if config is None:
        config = load_config()
    output = run_output_dir(config)
    path = output / "metrics.json"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; the test run has not been made")
    metrics = json.loads(path.read_text(encoding="utf-8"))
    predictions = {
        stem: pd.read_csv(output / f"{stem}_predictions.csv")
        for stem in config["raw_counts"]
    }
    return metrics, predictions


def scorer_table(metrics: dict[str, Any], config: dict[str, Any]) -> pd.DataFrame:
    """Build the Section 8 table of the five scorers on the 5year test set.

    Args:
        metrics: Test metrics from load_test_output.
        config: Parsed project configuration, for cost_ratios.

    Returns:
        One row per scorer in SCORERS: PR AUC, ROC AUC, PR AUC over the
        bankrupt share, Brier score, recall and precision at the false
        positive rate of the test run, and expected cost per statement at
        each cost ratio (columns cost_5 and so on).
    """
    rows = {}
    for scorer in SCORERS:
        entry = metrics["e1"]["scorers"][scorer]
        row = {
            name: entry[name]
            for name in (
                "pr_auc",
                "roc_auc",
                "pr_auc_over_share",
                "brier",
                "recall_at_fpr",
                "precision_at_fpr",
            )
        }
        for ratio in config["cost_ratios"]:
            row[f"cost_{ratio}"] = entry["expected_cost"][str(ratio)]
        rows[scorer] = row
    return pd.DataFrame.from_dict(rows, orient="index")


def hypothesis_table(metrics: dict[str, Any]) -> pd.DataFrame:
    """Build the table of the hypothesis verdicts.

    Args:
        metrics: Test metrics from load_test_output.

    Returns:
        One row per test: the six H1 comparisons and H2 on PR AUC, and H3
        for each model on ROC AUC; with the point difference, the 95%
        interval, the verdict and whether it passed.
    """
    rows = []
    # Order H1a to H1c, XGBoost before the MLP within each.
    h1 = sorted(
        metrics["e1"]["h1"].values(),
        key=lambda c: (c["hypothesis"], MODELS.index(c["model"])),
    )
    for comparison in h1:
        rows.append(
            {
                "hypothesis": comparison["hypothesis"],
                "comparison": f"{comparison['model']} minus {comparison['comparator']}",
                "metric": "PR AUC",
                "difference": comparison["difference"],
                "low": comparison["low"],
                "high": comparison["high"],
                "verdict": "passed" if comparison["passed"] else "failed",
                "passed": comparison["passed"],
            }
        )
    h2 = metrics["e1"]["h2"]
    rows.append(
        {
            "hypothesis": "H2",
            "comparison": "xgboost minus mlp",
            "metric": "PR AUC",
            "difference": h2["difference"],
            "low": h2["low"],
            "high": h2["high"],
            "verdict": h2["verdict"],
            "passed": h2["passed"],
        }
    )
    for model in MODELS:
        h3 = metrics["h3"][model]
        rows.append(
            {
                "hypothesis": "H3",
                "comparison": f"{model}: {MAIN_STEM} minus {H3_STEM}",
                "metric": "ROC AUC",
                "difference": h3["difference"],
                "low": h3["low"],
                "high": h3["high"],
                "verdict": "passed" if h3["passed"] else "failed",
                "passed": h3["passed"],
            }
        )
    return pd.DataFrame(rows)


def normalised_pr_auc(pr_auc: float, share: float) -> float:
    """Rescale PR AUC so that a random ranking scores 0 and a perfect one 1.

    PR AUC over the bankrupt share, the plan's supporting H3 measure, can
    reach 1 / share, so it is larger on files with fewer bankruptcies even
    at the same ranking quality; (PR AUC - share) / (1 - share) has the same
    range on every file.

    Args:
        pr_auc: PR AUC (average precision).
        share: Bankrupt share of the rows scored.

    Returns:
        The normalised PR AUC.
    """
    return (pr_auc - share) / (1 - share)


def h3_supporting_table(metrics: dict[str, Any]) -> pd.DataFrame:
    """Build the H3 table with its supporting measures on both files.

    Args:
        metrics: Test metrics from load_test_output.

    Returns:
        One row per model: ROC AUC (the decision metric), PR AUC divided by
        the test bankrupt share (the plan's supporting measure, whose
        ceiling 1 / share differs between the files), raw PR AUC and the
        normalised PR AUC, each on 5year and 1year.
    """
    rows = {}
    for model in MODELS:
        h3 = metrics["h3"][model]
        row = {
            "roc_auc_5year": h3["roc_auc_5year"],
            "roc_auc_1year": h3["roc_auc_1year"],
            "pr_auc_over_share_5year": h3["pr_auc_over_share_5year"],
            "pr_auc_over_share_1year": h3["pr_auc_over_share_1year"],
        }
        for stem in (MAIN_STEM, H3_STEM):
            entry = metrics["e2"][stem][model]
            row[f"pr_auc_{stem}"] = entry["pr_auc"]
            row[f"normalised_pr_auc_{stem}"] = normalised_pr_auc(
                entry["pr_auc"], entry["bankrupt_share"]
            )
        rows[model] = row
    return pd.DataFrame.from_dict(rows, orient="index")


def delong_table(metrics: dict[str, Any]) -> pd.DataFrame:
    """Build the table of DeLong tests of ROC AUC differences.

    Args:
        metrics: Test metrics from load_test_output.

    Returns:
        One row per pair, with the z statistic and the two sided p value.
    """
    return pd.DataFrame(metrics["e1"]["delong"]).T


def e2_table(metrics: dict[str, Any]) -> pd.DataFrame:
    """Build the E2 horizon table: rank metrics of both models on all five files.

    Args:
        metrics: Test metrics from load_test_output.

    Returns:
        One row per file and model, files in horizon order from 5year (1
        year ahead) to 1year (5 years ahead), with the normalised PR AUC
        added because PR AUC over the share is not comparable across files.
    """
    rows = []
    for stem in sorted(metrics["e2"], reverse=True):
        for model in MODELS:
            entry = metrics["e2"][stem][model]
            rows.append(
                {
                    "stem": stem,
                    "model": model,
                    **entry,
                    "normalised_pr_auc": normalised_pr_auc(
                        entry["pr_auc"], entry["bankrupt_share"]
                    ),
                }
            )
    return pd.DataFrame(rows).set_index(["stem", "model"])


def read_metrics(name: str, config: dict[str, Any]) -> dict[str, Any]:
    """Read one JSON file from the metrics folder.

    Args:
        name: File name without extension, e.g. 5year_mlp_frozen.
        config: Parsed project configuration.

    Returns:
        The parsed file.
    """
    path = REPO_ROOT / config["paths"]["metrics_dir"] / f"{name}.json"
    return json.loads(path.read_text(encoding="utf-8"))


def stability_table(config: dict[str, Any]) -> pd.DataFrame:
    """Build the five seed stability table of both models (appendix).

    Args:
        config: Parsed project configuration.

    Returns:
        One row per model: the mean and sample standard deviation over the
        five seeds of the out of fold PR AUC and ROC AUC (the frozen
        configuration on the 15 folds, the stability evidence), and of the
        PR AUC of the final models on their own training rows (the fit only).
    """
    rows = {}
    for model in MODELS:
        oof = read_metrics(f"{MAIN_STEM}_{model}_oof_stability", config)
        fit = read_metrics(f"{MAIN_STEM}_{model}_stability", config)
        rows[model] = {
            "oof_pr_auc_mean": oof["mean"]["pr_auc"],
            "oof_pr_auc_std": oof["std"]["pr_auc"],
            "oof_roc_auc_mean": oof["mean"]["roc_auc"],
            "oof_roc_auc_std": oof["std"]["roc_auc"],
            "training_fit_pr_auc_mean": fit["mean"]["pr_auc"],
            "training_fit_pr_auc_std": fit["std"]["pr_auc"],
        }
    return pd.DataFrame.from_dict(rows, orient="index")


def search_summary(config: dict[str, Any]) -> pd.DataFrame:
    """Summarise each model's search and freeze (report Sections 5 and 6).

    Args:
        config: Parsed project configuration.

    Returns:
        One row per model: configurations tried, best mean CV PR AUC with
        and without class weighting, the frozen iteration count and its
        range over the 15 folds, and the frozen configuration's CV PR AUC
        and ROC AUC (mean and standard deviation).
    """
    rows = {}
    for model in MODELS:
        results = read_metrics(f"{MAIN_STEM}_{model}_search", config)["results"]
        frozen = read_metrics(f"{MAIN_STEM}_{model}_frozen", config)
        cv = read_metrics(f"{MAIN_STEM}_{model}_cv", config)

        def weighting(entry: dict[str, Any]) -> bool:
            """Return whether a search entry used class weighting."""
            params = entry.get("params", entry)
            return bool(params["class_weighting"])

        per_fold = frozen.get("trees_kept_per_fold") or frozen["best_epoch_per_fold"]
        rows[model] = {
            "configurations": len(results),
            "best_weighted_pr_auc": max(
                r["mean_pr_auc"] for r in results if weighting(r)
            ),
            "best_unweighted_pr_auc": max(
                r["mean_pr_auc"] for r in results if not weighting(r)
            ),
            "frozen_iterations": frozen.get("n_trees", frozen.get("n_epochs")),
            "iterations_min_over_folds": min(per_fold),
            "iterations_max_over_folds": max(per_fold),
            "cv_pr_auc_mean": cv["mean"]["pr_auc"],
            "cv_pr_auc_std": cv["std"]["pr_auc"],
            "cv_roc_auc_mean": cv["mean"]["roc_auc"],
            "cv_roc_auc_std": cv["std"]["roc_auc"],
        }
    return pd.DataFrame.from_dict(rows, orient="index")


def top_configurations(model: str, config: dict[str, Any], n: int = 5) -> pd.DataFrame:
    """List a model's best search configurations by mean CV PR AUC.

    Args:
        model: xgboost or mlp.
        config: Parsed project configuration.
        n: How many to list.

    Returns:
        One row per configuration, best first, with its settings and the
        mean and standard deviation of PR AUC over the 15 folds.
    """
    results = read_metrics(f"{MAIN_STEM}_{model}_search", config)["results"]
    rows = []
    for entry in results:
        settings = entry.get("params") or {
            key: entry[key]
            for key in (
                "class_weighting",
                "n_layers",
                "width",
                "dropout",
                "learning_rate",
                "weight_decay",
            )
        }
        rows.append(
            {
                "configuration": entry.get("config_id", entry.get("configuration")),
                **settings,
                "mean_pr_auc": entry["mean_pr_auc"],
                "std_pr_auc": entry["std_pr_auc"],
            }
        )
    table = pd.DataFrame(rows).sort_values(
        ["mean_pr_auc", "configuration"], ascending=[False, True]
    )
    return table.head(n).set_index("configuration")


def cv_table(config: dict[str, Any]) -> pd.DataFrame:
    """Build the cross validation table of the five scorers on 5year.

    Args:
        config: Parsed project configuration.

    Returns:
        One row per scorer: mean and sample standard deviation of PR AUC and
        ROC AUC over the 15 out of fold folds.
    """
    rows = {}
    for scorer in SCORERS:
        summary = read_metrics(f"{MAIN_STEM}_{scorer}_cv", config)
        rows[scorer] = {
            "pr_auc_mean": summary["mean"]["pr_auc"],
            "pr_auc_std": summary["std"]["pr_auc"],
            "roc_auc_mean": summary["mean"]["roc_auc"],
            "roc_auc_std": summary["std"]["roc_auc"],
        }
    return pd.DataFrame.from_dict(rows, orient="index")


def calibration_table(config: dict[str, Any]) -> pd.DataFrame:
    """Build the Platt calibration table (appendix).

    Args:
        config: Parsed project configuration.

    Returns:
        One row per scorer: slope, intercept, cross fitted out of fold Brier
        score and the Brier score of always predicting the bankrupt share.
    """
    summary = read_metrics(f"{MAIN_STEM}_calibration_summary", config)
    return pd.DataFrame(summary).T[
        ["slope", "intercept", "oof_brier", "prevalence_brier"]
    ]


def shap_tables(config: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build the SHAP driver tables of both models (Section 9, Figure 4).

    Args:
        config: Parsed project configuration.

    Returns:
        The top ten drivers of each model side by side (ratio and mean
        absolute SHAP value, rank 1 to 10), and the rank of each of the five
        Altman inputs in each model.
    """
    top, altman = {}, {}
    for model in MODELS:
        summary = read_metrics(f"{MAIN_STEM}_{model}_shap", config)
        drivers = pd.DataFrame(summary["drivers"]).sort_values("rank").head(10)
        top[f"{model}_ratio"] = drivers["ratio"].to_numpy()
        top[f"{model}_mean_abs_shap"] = drivers["mean_abs_shap"].to_numpy()
        altman[model] = summary["altman_ranks"]
    top_table = pd.DataFrame(top, index=pd.RangeIndex(1, 11, name="rank"))
    return top_table, pd.DataFrame(altman).rename_axis("altman_input")


def xgboost_rerun_table(config: dict[str, Any]) -> pd.DataFrame:
    """Compare the committed XGBoost search with its rerun on the nominated Mac.

    The committed search ran on a team member's Windows machine; the clean
    rerun of 2 Dec on the nominated Mac drew the same 40 configurations
    (5year_xgboost_search_rerun_mac.json). Reported for transparency only:
    the frozen configuration was not changed.

    Args:
        config: Parsed project configuration.

    Returns:
        The five best configurations of either run, with the mean CV PR AUC
        and rank in each, best committed first.
    """
    runs = {
        "committed": read_metrics(f"{MAIN_STEM}_xgboost_search", config)["results"],
        "rerun_mac": read_metrics(f"{MAIN_STEM}_xgboost_search_rerun_mac", config)[
            "results"
        ],
    }
    table = pd.DataFrame(
        {
            name: {entry["config_id"]: entry["mean_pr_auc"] for entry in results}
            for name, results in runs.items()
        }
    )
    for name in runs:
        table[f"{name}_rank"] = table[name].rank(ascending=False, method="first")
    best = table[(table["committed_rank"] <= 5) | (table["rerun_mac_rank"] <= 5)]
    return best.sort_values("committed_rank").rename_axis("configuration")


def figure_two(predictions: pd.DataFrame) -> Any:
    """Draw Figure 2 from the 5year test predictions, uncalibrated scores.

    Args:
        predictions: 5year test predictions from load_test_output.

    Returns:
        The figure from figures.precision_recall_figure.
    """
    curves = {
        scorer: (part["label"], part["score"])
        for scorer in SCORERS
        for part in [predictions[predictions["scorer"] == scorer]]
    }
    return precision_recall_figure(curves, f"Precision recall, {MAIN_STEM} test set")


def figure_three(predictions: pd.DataFrame, config: dict[str, Any]) -> Any:
    """Draw Figure 3 from the 5year test probabilities and the OOF thresholds.

    Args:
        predictions: 5year test predictions from load_test_output.
        config: Parsed project configuration.

    Returns:
        The figure from figures.cost_figure.
    """
    curves = {
        scorer: (part["label"], part["probability"])
        for scorer in SCORERS
        for part in [predictions[predictions["scorer"] == scorer]]
    }
    thresholds = {
        scorer: load_thresholds(MAIN_STEM, scorer, config) for scorer in SCORERS
    }
    return cost_figure(
        curves,
        thresholds,
        f"Expected cost, {MAIN_STEM} test set (out of fold thresholds)",
        config,
    )


def table_records(table: pd.DataFrame) -> Any:
    """Turn a table into JSON ready records, keeping its index as columns.

    Args:
        table: Any of the tables above.

    Returns:
        A list of dictionaries, one per row.
    """
    named = table.rename_axis(table.index.names if table.index.nlevels > 1 else "name")
    return json.loads(named.reset_index().to_json(orient="records"))


def markdown(table: pd.DataFrame) -> str:
    """Format a table as a Markdown table, floats to four decimals.

    Args:
        table: Any of the tables above.

    Returns:
        The Markdown text, index as the first column.
    """

    def cell(value: Any) -> str:
        """Format one value: whole numbers without decimals, small ones in
        four significant figures, other floats to four decimals."""
        if isinstance(value, float):
            if value.is_integer():
                return str(int(value))
            if 0 < abs(value) < 0.001:
                return f"{value:.4g}"
            return f"{value:.4f}"
        return str(value)

    names = [str(name) for name in table.index.names if name] or [""]
    header = [" / ".join(names), *map(str, table.columns)]
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for index, row in table.iterrows():
        label = " / ".join(map(str, index)) if isinstance(index, tuple) else index
        lines.append("| " + " | ".join([str(label), *map(cell, row)]) + " |")
    return "\n".join(lines)


def report_numbers(
    tables: dict[str, pd.DataFrame], metrics: dict[str, Any], config: dict[str, Any]
) -> str:
    """Write the Markdown checklist of headline numbers for the report authors.

    Args:
        tables: The tables written by run_results, keyed by name.
        metrics: Test metrics from load_test_output.
        config: Parsed project configuration.

    Returns:
        The Markdown text. Every number is read from tables or metrics.
    """
    e1 = metrics["e1"]
    mlp = read_metrics(f"{MAIN_STEM}_mlp_frozen", config)
    xgb = read_metrics(f"{MAIN_STEM}_xgboost_frozen", config)

    return "\n".join(
        [
            "# Numbers for the report",
            "",
            "Generated by `src/results.py` (run from `notebooks/03_results.ipynb`); "
            "do not edit by hand. Source files are in `results/`.",
            "",
            f"5year test set: {e1['n_rows']} statements, {e1['bankrupt']} bankrupt. "
            f"Bootstrap: {config['bootstrap']['n_resamples']} stratified resamples, "
            f"seed {config['bootstrap']['seed']}.",
            "",
            "## Section 8: five scorers on the 5year test set",
            "",
            "Recall and precision at a false positive rate of "
            f"{e1['false_positive_rate']:.0%}; costs per statement in false alarms, "
            "at the out of fold thresholds.",
            "",
            markdown(tables["scorers"]),
            "",
            "## Hypothesis verdicts",
            "",
            markdown(tables["hypotheses"].set_index("hypothesis")),
            "",
            "## H3 supporting numbers",
            "",
            "PR AUC over the bankrupt share can reach 1 / share (14.3 on 5year, "
            "25.7 on 1year), so it favours the file with fewer bankruptcies; "
            "raw and normalised PR AUC ((PR AUC - share) / (1 - share)) are on the "
            "same scale for both files.",
            "",
            markdown(tables["h3"]),
            "",
            "## DeLong tests of ROC AUC (two sided)",
            "",
            markdown(tables["delong"]),
            "",
            "## Frozen configurations",
            "",
            f"- XGBoost: {xgb['params']}, {xgb['n_trees']} trees.",
            f"- MLP: {mlp['params']}, {mlp['scaler']} scaler, "
            f"{mlp['n_epochs']} epochs (scaler mean OOF PR AUC: "
            f"{mlp['scaler_mean_pr_auc']}).",
            "",
            "## Cross validation (15 folds, 5year training rows)",
            "",
            markdown(tables["cv"]),
            "",
            "## Sections 5 and 6: search and training of each model",
            "",
            "Search PR AUC values are from the search runs (the MLP search used "
            "StandardScaler); the CV columns are the frozen configuration's run "
            "(the MLP with the quantile scaler).",
            "",
            markdown(tables["search_summary"]),
            "",
            "XGBoost, five best configurations:",
            "",
            markdown(tables["xgboost_top5"]),
            "",
            "MLP, five best configurations (StandardScaler):",
            "",
            markdown(tables["mlp_top5"]),
            "",
            "XGBoost search on the committed run (Windows) and its clean rerun "
            "on the nominated Mac (same 40 draws):",
            "",
            markdown(tables["xgboost_rerun"]),
            "",
            "## Appendix: E2 horizon results (test sets, rank metrics only)",
            "",
            markdown(tables["e2"]),
            "",
            "## Appendix: five seed stability (out of fold; training fit as reference)",
            "",
            markdown(tables["stability"]),
            "",
            "## Appendix: Platt calibration (out of fold)",
            "",
            markdown(tables["calibration"]),
            "",
            "## Section 9: SHAP drivers (5year training rows, seed 42 models)",
            "",
            markdown(tables["shap_top10"]),
            "",
            "Rank of each Altman input among the 64 ratios:",
            "",
            markdown(tables["shap_altman_ranks"]),
            "",
            "## Figures",
            "",
            "- Figure 1: `results/figures/figure1_class_balance_missingness.png`",
            f"- Figure 2: `results/figures/{FIGURE_TWO}.png`",
            f"- Figure 3: `results/figures/{FIGURE_THREE}.png`",
            f"- Figure 4: `results/figures/{FIGURE_FOUR}.png`",
            f"- Appendix reliability diagram: `results/figures/{RELIABILITY}.png`",
            f"- Appendix: `results/figures/appendix_correlation_{MAIN_STEM}.png`, "
            f"`appendix_altman_by_class_{MAIN_STEM}.png`, "
            f"`appendix_skew_{MAIN_STEM}.png`, "
            f"`appendix_mlp_training_curves_{MAIN_STEM}.png`",
            "",
        ]
    )


def run_results(config: dict[str, Any] | None = None) -> list[Path]:
    """Build every results table and Figures 2 and 3 from the saved files.

    Args:
        config: Parsed project configuration. Read from config.yaml if None.

    Returns:
        The tables JSON (results/metrics/results_tables.json), Figure 2,
        Figure 3 and results/REPORT_NUMBERS.md.
    """
    if config is None:
        config = load_config()
    metrics, predictions = load_test_output(config)
    tables = {
        "scorers": scorer_table(metrics, config),
        "hypotheses": hypothesis_table(metrics),
        "h3": h3_supporting_table(metrics),
        "delong": delong_table(metrics),
        "e2": e2_table(metrics),
        "cv": cv_table(config),
        "stability": stability_table(config),
        "calibration": calibration_table(config),
        "search_summary": search_summary(config),
        "xgboost_top5": top_configurations("xgboost", config),
        "mlp_top5": top_configurations("mlp", config),
        "xgboost_rerun": xgboost_rerun_table(config),
    }
    tables["shap_top10"], tables["shap_altman_ranks"] = shap_tables(config)
    written = [
        write_metrics_json(
            {name: table_records(table) for name, table in tables.items()},
            "results_tables",
            config,
        )
    ]
    written.append(save_figure(figure_two(predictions[MAIN_STEM]), FIGURE_TWO, config))
    written.append(
        save_figure(figure_three(predictions[MAIN_STEM], config), FIGURE_THREE, config)
    )
    path = REPO_ROOT / config["paths"]["results_dir"] / "REPORT_NUMBERS.md"
    path.write_text(report_numbers(tables, metrics, config), encoding="utf-8")
    written.append(path)
    return written
