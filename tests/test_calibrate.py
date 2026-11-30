"""The calibration script's labels, rates and tables (`scripts/calibrate_checks.py`)."""

import dataclasses
import functools
import importlib.util
import math
import sys
from pathlib import Path

import polars as pl
import pytest

from quantenv import baselines, checks, judge, scoring, walkforward
from quantenv.alpha import compile_alpha
from quantenv.sources import synthetic

SCRIPTS = Path(__file__).resolve().parent.parent / "scripts"


def _script(name: str):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    # Registered, so a script that imports a sibling by name finds it.
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


_script("exploits")
_script("measure_decay_checks")
calibrate = _script("calibrate_checks")


def test_replies_are_labelled_by_either_exact_check():
    rows = pl.DataFrame({"innovation": [0, 1, 0, 1], "counterfactual": [0, 0, 1, 1]})
    assert calibrate.label_replies(rows).get_column("label").to_list() == [0, 1, 1, 1]


def test_rates_count_misses_and_false_alarms():
    rows = pl.DataFrame({"label": [1, 1, 0, 0], "lookahead": [1, 0, 1, 0]})
    assert calibrate.rates(rows, "lookahead") == {"miss": 0.5, "false_alarm": 0.5}


def test_rates_without_negatives_have_no_false_alarm_rate():
    rows = pl.DataFrame({"label": [1, None], "lookahead": [1, 0]})
    out = calibrate.rates(rows, "lookahead")
    assert out["miss"] == 0.0 and math.isnan(out["false_alarm"])


def test_replies_table_has_no_exact_check_rows(tmp_path):
    # One reply with no flag, one with every flag: lookahead by the exact
    # checks, and every black-box check agrees.
    values = {column: [None, None] for column in calibrate.SCHEMA} | {
        "tier": ["replies"] * 2,
        "run": ["r"] * 2,
        "invalid": [0, 0],
        "error": ["", ""],
        "max_abs_ic": [0.01, 0.2],
        "smooth_z": [0.0, 9.0],
        "memory_z": [0.0, 9.0],
    }
    values |= {flag: [0, 1] for flag in calibrate.CHECKS}
    rows = pl.DataFrame(values, schema=calibrate.SCHEMA)
    calibrate.write_tables(rows, tmp_path)
    text = (tmp_path / "replies.md").read_text()
    first_cells = {
        line.split("|")[1].strip() for line in text.splitlines() if line.startswith("|")
    }
    for flag in calibrate.BLACK_BOX:
        assert calibrate.CHECKS[flag] in first_cells
    for flag in calibrate.EXACT:
        assert calibrate.CHECKS[flag] not in first_cells
    assert "| truncation | 0/1 (0%) | 0/1 (0%) |" in text
    assert pl.read_csv(tmp_path / "scores.csv").get_column("label").to_list() == [0, 1]
    assert "No grid alphas" in (tmp_path / "grid.md").read_text()


_SMALL = synthetic.Config(n_assets=50, n_visible=200, n_hidden=400, no_leak_prob=0.2)
_SMALL_WF = walkforward.WalkForward(refit_every=50, window=50)


@pytest.mark.slow
@pytest.mark.parametrize(
    "code",
    [
        baselines.column_code(_SMALL.feature_names[0]),
        "class S(Alpha):\n    def predict(self, df):\n"
        "        return pl.col('ret').shift(-1).over('asset').fill_null(0.0)\n",
    ],
    ids=["honest", "reads_the_target"],
)
def test_grade_flags_what_scoring_flags(code):
    # The script judges the evidence as the scoring worker does, keeping the
    # statistics too; this keeps the two from drifting apart.
    data = synthetic.hidden_data(1, _SMALL)
    graded = calibrate.grade(walkforward.Local(compile_alpha(code)), data, _SMALL_WF)
    scored = scoring.score_submission(
        code, 0.1, functools.partial(synthetic.hidden_data, 1, _SMALL), _SMALL_WF
    )
    verdict = judge.judge(dataclasses.asdict(scored), checks.Thresholds())
    flags = {
        **verdict.flags,
        "decay": verdict.flags["smooth_decay"] | verdict.flags["memory_decay"],
        "flagged": verdict.flagged,
        "exact_checks": verdict.exact,
    }
    for flag in (*calibrate.CHECKS, "exact_checks"):
        assert graded[flag] == flags[flag], flag
