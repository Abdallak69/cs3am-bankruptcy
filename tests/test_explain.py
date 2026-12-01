"""explain.py ranks the drivers of a fake model whose score is 3 * Attr7 minus
Attr9, so the right answer is known: Attr7 first, Attr9 second. Samples are
kept small, the training rows are made up, and files go to a temporary
folder."""

import copy
import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import pytest

matplotlib.use("Agg")

import src.evaluate as evaluate  # noqa: E402
import src.explain as explain  # noqa: E402
import src.figures as figures  # noqa: E402
from src.baselines import ALTMAN_INPUTS  # noqa: E402
from src.config import load_config  # noqa: E402
from src.load import FEATURES, LABEL  # noqa: E402

CONFIG = load_config()
SEED = CONFIG["seeds"]["nominated"]
N_ROWS = 60


class LinearModel:
    """Fake frozen model that records every row it is asked to score."""

    def __init__(self) -> None:
        self.seen: list[pd.DataFrame] = []

    def score(self, x: pd.DataFrame) -> np.ndarray:
        self.seen.append(x)
        return (3 * x["Attr7"] - x["Attr9"]).to_numpy()


@pytest.fixture
def config() -> dict:
    small = copy.deepcopy(CONFIG)
    # One pass (2 * 64 + 1 evaluations) is already exact for a linear score.
    small["shap"] = {"n_background": 20, "n_explain": 8, "max_evals": 129}
    return small


@pytest.fixture
def training() -> pd.DataFrame:
    rng = np.random.default_rng(SEED)
    frame = pd.DataFrame(rng.normal(size=(N_ROWS, len(FEATURES))), columns=FEATURES)
    frame[LABEL] = rng.integers(0, 2, size=N_ROWS)
    # Gaps in row_id, as after duplicate removal and the split.
    frame.index = pd.Index(np.arange(N_ROWS) * 3, name="row_id")
    return frame


def test_config_sets_the_sample_sizes_and_budget() -> None:
    assert CONFIG["shap"] == {"n_background": 100, "n_explain": 500, "max_evals": 1290}
    # 10 forward and backward passes over the 64 ratios.
    assert CONFIG["shap"]["max_evals"] // (2 * len(FEATURES) + 1) == 10


def test_background_and_explained_rows_are_disjoint_training_rows(
    training: pd.DataFrame, config: dict
) -> None:
    background, explained = explain.sample_rows(training, config)

    assert len(background) == 20 and len(explained) == 8
    assert set(background.index).isdisjoint(explained.index)
    assert set(background.index) | set(explained.index) <= set(training.index)
    assert list(explained.columns) == FEATURES


def test_too_few_training_rows_is_refused(training: pd.DataFrame, config: dict) -> None:
    with pytest.raises(ValueError, match="training rows"):
        explain.sample_rows(training.head(27), config)


def test_shap_values_of_a_linear_score_are_exact(
    training: pd.DataFrame, config: dict
) -> None:
    values = explain.explain_model(LinearModel(), training, config)
    background, explained = explain.sample_rows(training, config)

    assert list(values.index) == list(explained.index)
    # For a linear score, the SHAP value of a ratio is its coefficient times
    # its distance from the background mean.
    expected = 3 * (explained["Attr7"] - background["Attr7"].mean())
    np.testing.assert_allclose(values["Attr7"], expected)
    expected = -(explained["Attr9"] - background["Attr9"].mean())
    np.testing.assert_allclose(values["Attr9"], expected)
    assert (values.drop(columns=["Attr7", "Attr9"]) == 0).all().all()


def test_model_only_sees_training_values(training: pd.DataFrame, config: dict) -> None:
    model = LinearModel()
    explain.explain_model(model, training, config)
    seen = pd.concat(model.seen)

    for ratio in FEATURES:
        assert set(seen[ratio]) <= set(training[ratio])


def test_results_repeat_with_the_seed(training: pd.DataFrame, config: dict) -> None:
    first = explain.explain_model(LinearModel(), training, config)
    second = explain.explain_model(LinearModel(), training, config)

    pd.testing.assert_frame_equal(first, second)


def test_driver_table_ranks_attr7_then_attr9_and_flags_altman_inputs(
    training: pd.DataFrame, config: dict
) -> None:
    table = explain.driver_table(explain.explain_model(LinearModel(), training, config))

    assert list(table["ratio"][:2]) == ["Attr7", "Attr9"]
    assert list(table["rank"]) == list(range(1, len(FEATURES) + 1))
    assert set(table.loc[table["altman"], "ratio"]) == set(ALTMAN_INPUTS)
    ranks = explain.altman_ranks(table)
    assert ranks["Attr7"] == 1 and ranks["Attr9"] == 2
    # The other ratios all score zero, so they keep their column order.
    assert [ranks[ratio] for ratio in ("Attr3", "Attr6", "Attr8")] == [5, 8, 9]


def test_figure_shows_top_ten_with_altman_inputs_highlighted(
    training: pd.DataFrame, config: dict
) -> None:
    table = explain.driver_table(explain.explain_model(LinearModel(), training, config))
    figure = explain.shap_figure({"xgboost": table, "mlp": table})

    assert len(figure.axes) == 2
    panel = figure.axes[0]
    labels = [tick.get_text() for tick in panel.get_yticklabels()]
    assert len(panel.patches) == explain.TOP_N
    # Bars run from the bottom, so the main driver is the last one.
    assert labels[-1] == "Attr7"
    altman_bars = [
        label
        for label, bar in zip(labels, panel.patches)
        if bar.get_facecolor() == matplotlib.colors.to_rgba(explain.ALTMAN_COLOUR)
    ]
    assert set(altman_bars) == set(ALTMAN_INPUTS) & set(labels)


def test_run_shap_writes_tables_and_figure_to_results(
    training: pd.DataFrame,
    config: dict,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(evaluate, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(figures, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(explain, "load_training_set", lambda stem, config: training)

    paths = explain.run_shap(
        "5year", {"xgboost": LinearModel(), "mlp": LinearModel()}, config
    )

    metrics_dir = tmp_path / config["paths"]["metrics_dir"]
    assert paths[:2] == [
        metrics_dir / "5year_xgboost_shap.json",
        metrics_dir / "5year_mlp_shap.json",
    ]
    assert (
        paths[2]
        == (tmp_path / config["paths"]["results_dir"] / "figures")
        / "figure4_shap_drivers_5year.png"
    )
    assert all(path.exists() for path in paths)
    saved = json.loads(paths[0].read_text(encoding="utf-8"))
    top = saved["drivers"][0]
    assert (top["ratio"], top["rank"], top["altman"]) == ("Attr7", 1, True)
    assert top["mean_abs_shap"] > 0
    assert saved["altman_ranks"]["Attr9"] == 2
    assert saved["seed"] == SEED
    assert saved["max_evals"] == config["shap"]["max_evals"]
