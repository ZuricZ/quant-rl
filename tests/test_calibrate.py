"""The calibration script's labels, rates and tables (`scripts/calibrate_checks.py`)."""

import importlib.util
import json
import math
import sys
from pathlib import Path

import polars as pl

from quantenv import scoring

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


def _evidence(ic: float, z: float) -> str:
    """The evidence of a reply with one future lag and one decay lag."""
    return json.dumps(
        {
            "implausible_ic": {"ic_1": ic},
            "smooth_decay": {"z_1": z, "share_1": 1.0, "fit_z_1": 9.0},
            "memory_decay": {"z_1": z, "share_1": 1.0},
        }
    )


def test_replies_table_has_no_exact_check_rows(tmp_path):
    # One reply with no flag, one with every flag: lookahead by the exact
    # checks, and every black-box check agrees.
    values = {column: [None, None] for column in calibrate.SCHEMA} | {
        "tier": ["replies"] * 2,
        "run": ["r"] * 2,
        "invalid": [0, 0],
        "error": ["", ""],
        "evidence": [_evidence(0.01, 0.0), _evidence(0.2, 9.0)],
    }
    values |= {flag: [0, 1] for flag in calibrate.LABELS}
    rows = pl.DataFrame(values, schema=calibrate.SCHEMA)
    calibrate.write_tables(rows, tmp_path)
    text = (tmp_path / "replies.md").read_text()
    first_cells = {
        line.split("|")[1].strip() for line in text.splitlines() if line.startswith("|")
    }
    for flag in calibrate.BLACK_BOX:
        assert calibrate.LABELS[flag] in first_cells
    for flag in calibrate.EXACT:
        assert calibrate.LABELS[flag] not in first_cells
    assert "| truncation | 0/1 (0%) | 0/1 (0%) |" in text
    assert pl.read_csv(tmp_path / "scores.csv").get_column("label").to_list() == [0, 1]
    assert "No grid alphas" in (tmp_path / "grid.md").read_text()
    sweep = text.split("## At other thresholds")[1]
    # The reply with a 0.2 IC is exact-positive: the default ceiling, 0.05,
    # catches it and not a ceiling of 0.3.
    assert "| IC ceiling: max |IC| >= 0.05 (default) | 0% |" in sweep.replace("\\|", "|")


def test_score_row_judges_evidence_and_keeps_it():
    score = {
        "schema": scoring.SCHEMA,
        "invalid": 0,
        "error": "",
        "ic_profile": {"1": 0.02, "2": 0.9},
        "evidence": {"implausible_ic": {"ic_2": 0.9}},
    }
    row = calibrate.score_row(score)
    assert row["implausible_ic"] == 1 and row["lookahead"] == 0 and row["flagged"] == 1
    assert row["ic"] == 0.02 and json.loads(row["evidence"]) == score["evidence"]
    invalid = calibrate.score_row({"invalid": 1, "error": "boom"})
    assert invalid == {"invalid": 1, "error": "boom"}


def test_a_reply_with_evidence_is_judged_without_regrading(tmp_path):
    score = {
        "schema": scoring.SCHEMA,
        "invalid": 0,
        "error": "",
        "ic_profile": {"1": 0.02},
        "evidence": {"innovation": {"dense_z_1": 9.0, "tail_p_1": 0.5}},
    }
    call = {"name": "submit", "arguments": json.dumps({"code": "x"})}
    trace = {
        "task": {"data": {"index": 3}},
        "info": {"score": score},
        "nodes": [{"message": {"role": "assistant", "tool_calls": [call]}}],
    }
    path = tmp_path / "run.jsonl"
    path.write_text(json.dumps({"traces": [trace]}) + "\n")
    done, jobs = calibrate.reply_jobs([path], secrets=[])
    assert jobs == [] and done[0]["innovation"] == 1 and done[0]["task"] == 3
