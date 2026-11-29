"""The calibration script's labels, rates and tables (`scripts/calibrate_checks.py`)."""

import importlib.util
import math
import sys
from pathlib import Path

import polars as pl

SCRIPTS = Path(__file__).resolve().parent.parent / "scripts"


def _script(name: str):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    # Registered, so a script that imports a sibling by name finds it.
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


_script("exploits")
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
