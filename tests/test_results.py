"""results.py builds the Section 8 tables, Figures 2 and 3, the appendix
tables and REPORT_NUMBERS.md from saved files only. A fake test run on
synthetic rows, with fake models, is written to a temporary folder."""

import copy
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd
import pytest

matplotlib.use("Agg")

import src.evaluate as evaluate  # noqa: E402
import src.results as results  # noqa: E402
from src.calibrate import PlattCalibrator  # noqa: E402
from src.config import load_config  # noqa: E402
from src.load import FEATURES, LABEL  # noqa: E402

CONFIG = load_config()


@dataclass
class FakeModel:
    column: str

    def score(self, x: pd.DataFrame) -> np.ndarray:
        return x[self.column].to_numpy()


def synthetic_frame(seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    labels = np.zeros(300, dtype=int)
    labels[:30] = 1
    frame = pd.DataFrame(rng.normal(size=(300, len(FEATURES))), columns=FEATURES)
    frame["Attr1"] += 2 * labels
    frame[LABEL] = labels
    frame.index.name = "row_id"
    return frame


def write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))


@pytest.fixture
def fake_run(tmp_path: Path) -> dict[str, Any]:
    """Write a fake single test run and every file results.py reads."""
    config = copy.deepcopy(CONFIG)
    config["paths"]["results_dir"] = str(tmp_path)
    config["paths"]["metrics_dir"] = str(tmp_path / "metrics")
    config["bootstrap"]["n_resamples"] = 50
    columns = {
        "original_z": "Attr2",
        "refitted_z": "Attr3",
        "logistic": "Attr4",
        "xgboost": "Attr1",
        "mlp": "Attr5",
    }
    models = {scorer: FakeModel(column) for scorer, column in columns.items()}
    calibrators = {s: PlattCalibrator(s, slope=1.0, intercept=-2.0) for s in columns}
    thresholds = {s: {r: 0.2 for r in config["cost_ratios"]} for s in columns}
    for scorer, chosen in thresholds.items():
        path = evaluate.thresholds_path("5year", scorer, config)
        write_json(path, {str(r): t for r, t in chosen.items()})

    frames = {stem: synthetic_frame(i) for i, stem in enumerate(config["raw_counts"])}
    e1 = evaluate.score_test_set(
        models, calibrators, thresholds, frames["5year"], config
    )
    output = evaluate.run_output_dir(config)
    output.mkdir(parents=True)
    e2, parts = {}, {}
    for stem, frame in frames.items():
        chosen = models if stem == "5year" else {m: models[m] for m in evaluate.MODELS}
        predictions = evaluate.predict_test_rows(
            chosen, frame, calibrators if stem == "5year" else None
        )
        predictions.to_csv(output / f"{stem}_predictions.csv", index=False)
        e2[stem] = {
            m: evaluate.rank_metrics(frame[LABEL], models[m].score(frame))
            for m in evaluate.MODELS
        }
        parts[stem] = predictions
    h3 = {
        m: evaluate.h3_test(
            frames["5year"][LABEL],
            models[m].score(frames["5year"]),
            frames["1year"][LABEL],
            models[m].score(frames["1year"]),
            42,
            50,
        )
        for m in evaluate.MODELS
    }
    write_json(output / "metrics.json", {"e1": e1, "e2": e2, "h3": h3})

    metrics_dir = tmp_path / "metrics"
    summary = {"mean": {"pr_auc": 0.5, "roc_auc": 0.9}}
    summary["std"] = {"pr_auc": 0.01, "roc_auc": 0.01}
    for scorer in evaluate.SCORERS:
        write_json(metrics_dir / f"5year_{scorer}_cv.json", summary)
    for model in evaluate.MODELS:
        write_json(
            metrics_dir / f"5year_{model}_stability.json",
            {**summary, "rows": "training"},
        )
        write_json(metrics_dir / f"5year_{model}_oof_stability.json", summary)
    calibration = {"slope": 1.0, "intercept": -2.0, "oof_brier": 0.05}
    calibration["prevalence_brier"] = 0.06
    write_json(
        metrics_dir / "5year_calibration_summary.json",
        {s: calibration for s in evaluate.SCORERS},
    )
    for model in evaluate.MODELS:
        drivers = [
            {"ratio": f, "mean_abs_shap": 1.0 / (i + 1), "rank": i + 1, "altman": False}
            for i, f in enumerate(FEATURES)
        ]
        write_json(
            metrics_dir / f"5year_{model}_shap.json",
            {"drivers": drivers, "altman_ranks": {"Attr3": 3, "Attr6": 6}},
        )
    write_json(
        metrics_dir / "5year_xgboost_frozen.json",
        {"params": {}, "n_trees": 3, "trees_kept_per_fold": [2, 3, 4]},
    )
    write_json(
        metrics_dir / "5year_mlp_frozen.json",
        {
            "params": {},
            "scaler": "standard",
            "n_epochs": 3,
            "best_epoch_per_fold": [2, 3, 4],
            "scaler_mean_pr_auc": {},
        },
    )
    xgb_search = [
        {
            "config_id": i,
            "params": {"class_weighting": i % 2 == 0, "max_depth": 3},
            "mean_pr_auc": 0.5 + i / 100,
            "std_pr_auc": 0.01,
        }
        for i in range(8)
    ]
    write_json(metrics_dir / "5year_xgboost_search.json", {"results": xgb_search})
    rerun = [{**e, "mean_pr_auc": 0.6 - e["config_id"] / 100} for e in xgb_search]
    write_json(metrics_dir / "5year_xgboost_search_rerun_mac.json", {"results": rerun})
    mlp_search = [
        {
            "configuration": i,
            "class_weighting": i % 2 == 0,
            "n_layers": 1,
            "width": 64,
            "dropout": 0.1,
            "learning_rate": 0.001,
            "weight_decay": 0.0001,
            "mean_pr_auc": 0.4 + i / 100,
            "std_pr_auc": 0.02,
        }
        for i in range(6)
    ]
    write_json(metrics_dir / "5year_mlp_search.json", {"results": mlp_search})
    return {"config": config, "e1": e1, "h3": h3}


def test_tables_hold_every_scorer_and_hypothesis(fake_run: dict[str, Any]) -> None:
    config = fake_run["config"]
    metrics, predictions = results.load_test_output(config)

    scorers = results.scorer_table(metrics, config)
    hypotheses = results.hypothesis_table(metrics)
    e2 = results.e2_table(metrics)

    assert list(scorers.index) == list(evaluate.SCORERS)
    assert (
        scorers.loc["xgboost", "pr_auc"]
        == fake_run["e1"]["scorers"]["xgboost"]["pr_auc"]
    )
    assert [f"cost_{r}" for r in config["cost_ratios"]] == list(scorers.columns[-4:])
    assert list(hypotheses["hypothesis"]).count("H2") == 1
    assert list(hypotheses["hypothesis"]).count("H3") == 2
    assert len(hypotheses) == 6 + 1 + 2
    assert len(e2) == 2 * len(config["raw_counts"])
    assert set(predictions) == set(config["raw_counts"])


def test_run_results_writes_tables_figures_and_report_numbers(
    fake_run: dict[str, Any],
) -> None:
    written = results.run_results(fake_run["config"])

    names = [path.name for path in written]
    assert names == [
        "results_tables.json",
        f"{results.FIGURE_TWO}.png",
        f"{results.FIGURE_THREE}.png",
        "REPORT_NUMBERS.md",
    ]
    assert all(path.is_file() for path in written)
    tables = json.loads(written[0].read_text())
    assert len(tables["scorers"]) == len(evaluate.SCORERS)
    text = written[-1].read_text()
    assert "| xgboost |" in text and "H2" in text
    assert len(tables["shap_top10"]) == 10
    assert len(tables["xgboost_top5"]) == 5 and len(tables["mlp_top5"]) == 5
    assert "normalised_pr_auc_1year" in tables["h3"][0]


def test_load_test_output_needs_the_test_run(tmp_path: Path) -> None:
    config = copy.deepcopy(CONFIG)
    config["paths"]["results_dir"] = str(tmp_path)

    with pytest.raises(FileNotFoundError, match="test run"):
        results.load_test_output(config)


def test_normalised_pr_auc_maps_random_to_zero_and_perfect_to_one() -> None:
    assert results.normalised_pr_auc(0.07, 0.07) == pytest.approx(0.0)
    assert results.normalised_pr_auc(1.0, 0.04) == pytest.approx(1.0)


def test_top_configurations_are_ranked_best_first(fake_run: dict[str, Any]) -> None:
    table = results.top_configurations("xgboost", fake_run["config"], n=3)

    assert list(table.index) == [7, 6, 5]
    assert list(table["mean_pr_auc"]) == sorted(table["mean_pr_auc"], reverse=True)
    summary = results.search_summary(fake_run["config"])
    assert summary.loc["xgboost", "best_unweighted_pr_auc"] == pytest.approx(0.57)
    assert summary.loc["xgboost", "iterations_max_over_folds"] == 4
