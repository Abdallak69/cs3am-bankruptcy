"""eda.py counts the class balance of every file, profiles the ratios of the
training rows only, and saves the summary JSON and Figure 1. Files go to a
temporary folder."""

import copy
import json
from pathlib import Path
from typing import Any

import matplotlib
import pytest

matplotlib.use("Agg")

import src.eda as eda  # noqa: E402
from src.config import load_config  # noqa: E402
from src.load import FEATURES  # noqa: E402
from src.split import load_training_set  # noqa: E402

CONFIG = load_config()


@pytest.fixture
def tmp_config(tmp_path: Path) -> dict[str, Any]:
    config = copy.deepcopy(CONFIG)
    config["paths"]["results_dir"] = str(tmp_path)
    config["paths"]["metrics_dir"] = str(tmp_path / "metrics")
    return config


def test_class_balance_matches_the_published_and_training_counts() -> None:
    balance = eda.class_balance(CONFIG)

    assert list(balance.index) == list(CONFIG["raw_counts"])
    for stem, raw in CONFIG["raw_counts"].items():
        row = balance.loc[stem]
        assert row["raw_rows"] == raw["rows"]
        assert row["rows"] == raw["rows"] - row["duplicates_removed"]
        assert row["training_rows"] == len(load_training_set(stem, CONFIG))
        assert 0 < row["bankrupt_share"] < 0.1


def test_ratio_profile_uses_the_training_rows_only(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def refuse(*args: object, **kwargs: object) -> None:
        raise AssertionError("ratio_profile must not read the whole file")

    monkeypatch.setattr(eda, "load_file", refuse)
    profile = eda.ratio_profile("5year", CONFIG)

    assert list(profile.index) == FEATURES
    assert (profile["missing_or_infinite_share"] >= profile["missing_share"]).all()
    assert profile["altman_input"].sum() == 5


def test_run_eda_writes_the_summary_and_figure_one(
    tmp_config: dict[str, Any],
) -> None:
    json_path, figure_path = eda.run_eda(tmp_config)

    summary = json.loads(json_path.read_text())
    assert sorted(summary["class_balance"]) == sorted(CONFIG["raw_counts"])
    assert len(summary["ratio_profile"]) == len(FEATURES)
    assert figure_path.name == "figure1_class_balance_missingness.png"
    assert figure_path.is_file()
