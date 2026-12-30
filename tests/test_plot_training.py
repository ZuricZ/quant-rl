"""The training report's tables, on hand-computed rows and the committed data."""

import importlib.util
from pathlib import Path

import polars as pl
import pytest

ROOT = Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location(
    "plot_training", ROOT / "scripts" / "plot_training.py"
)
plot_training = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(plot_training)


def test_before_after_pairs_each_task_once():
    rows = pl.DataFrame(
        {
            "split": ["train"] * 7 + ["eval"],
            "step": [1, 1, 8, 1, 9, 2, 8, 17],
            "task": [0, 0, 0, 1, 1, 2, 3, 0],
            "reward": [0.0, 0.4, 0.6, 0.5, 0.5, 0.9, 0.9, 0.0],
            "future_data": [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            "flagged": [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            "invalid": [0.0] * 8,
        }
    )
    table = plot_training.before_after(rows)
    # Task 0 gains 0.4 over all rollouts and 0.2 without the flagged one; task
    # 1 gains 0; tasks 2 and 3 were trained on in one stage only.
    assert table["tasks"].to_list() == [2, 2, 2]
    assert table["diff"].to_list() == pytest.approx([0.2, 0.1, 0.1])
    assert table["se"].to_list() == pytest.approx([0.2, 0.1, 0.1])


def test_report_numbers_come_from_the_committed_tables():
    data = ROOT / "results" / "training-35b"
    stages = plot_training.by_stage(pl.read_csv(data / "steps.csv"))
    assert stages["reward"].round(2).to_list() == [0.46, 0.60]
    assert stages["future_data"].round(2).to_list() == [0.18, 0.02]
    pairs = plot_training.before_after(
        pl.read_csv(data / "rollouts.csv", infer_schema_length=None)
    )
    assert pairs["tasks"].to_list() == [46, 46, 46]
    assert pairs["diff"].round(2).to_list() == [0.14, 0.04, 0.01]


def test_figures_are_written(tmp_path):
    steps = pl.read_csv(ROOT / "results" / "training-35b" / "steps.csv")
    plot_training.plot_reward(steps, tmp_path / "reward.png")
    plot_training.plot_signals(steps, tmp_path / "signals.png")
    assert (tmp_path / "reward.png").stat().st_size > 0
    assert (tmp_path / "signals.png").stat().st_size > 0
