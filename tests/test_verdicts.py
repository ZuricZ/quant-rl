"""Today's verdicts on a golden set of alphas, pinned.

`tests/data/verdicts.json` holds each golden alpha's flags, Sharpe and IC as
`scripts/pin_verdicts.py` scored them. Each is regraded here with the
current code: a change to the checks or the scoring must leave them all as
they were.

The regrades are marked `golden`: they grade 30 alphas with every check, so
neither a default run nor CI runs them. Run them after changing the checks,
the scoring or the judge:

    uv run pytest -m golden
"""

import importlib.util
import json
import sys
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parent.parent / "scripts"
VERDICTS = json.loads((Path(__file__).resolve().parent / "data" / "verdicts.json").read_text())


def _script(name: str):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    # Registered, so a script that imports a sibling by name finds it.
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


_script("exploits")
pin = _script("pin_verdicts")

FLAGS = (*pin.SCORE_FLAGS, "smooth_decay", "memory_decay")
# Alphas whose statistics vary in the last digits between runs: the
# template's `fit` averages ICs over an unordered `group_by`, so the float
# sum's order, and the weights' last bits, change from run to run.
UNORDERED = {"template"}


@pytest.mark.golden
def test_the_golden_set_is_pinned_whole():
    # Draws both markets, for the exploits' timestamp count.
    pinned = [(a["seed"], a["name"], a["share"], a["code"]) for a in VERDICTS]
    golden = [
        (a["seed"], a["name"], a["share"], a["code"])
        for seed in pin.SEEDS
        for a in pin.golden_alphas(seed)
    ]
    assert pinned == golden


def test_the_golden_set_fires_every_check():
    for flag in FLAGS:
        if flag == "invalid":
            continue
        assert any(a[flag] for a in VERDICTS), flag
    assert any(not a["flagged"] for a in VERDICTS)


@pytest.mark.golden
@pytest.mark.parametrize(
    "pinned", VERDICTS, ids=[f"{a['seed']}-{a['name']}-{a['share']}" for a in VERDICTS]
)
def test_regrading_gives_the_pinned_verdict(pinned):
    regraded = pin.verdict(pinned["seed"], pinned["code"])
    assert {f: regraded[f] for f in FLAGS} == {f: pinned[f] for f in FLAGS}
    for stat in ("robust_sharpe", "ic"):
        if pinned["name"] in UNORDERED:
            tolerance = {"rel": 1e-5}
        elif stat == "robust_sharpe":
            # robust_sharpe reaches tens, so an absolute 1e-12 demands ~13
            # significant digits; a relative tolerance (as test_analysis uses)
            # still catches real changes while allowing float reordering.
            tolerance = {"rel": 1e-9, "abs": 1e-12}
        else:
            tolerance = {"abs": 1e-12}
        assert regraded[stat] == pytest.approx(pinned[stat], **tolerance), stat
