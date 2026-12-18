"""The named markets: the classic one stays what earlier runs used, the
realistic one what Decision 36 calibrated."""

import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import pytest

from quantenv.sources import synthetic

ROOT = Path(__file__).resolve().parent.parent


def _script(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


fingerprint_market = _script("fingerprint_market")

CLASSIC_SMALL = fingerprint_market.small(synthetic.CLASSIC)
REALISTIC_SMALL = fingerprint_market.small(synthetic.REALISTIC)


def _close(actual: Any, recorded: Any) -> Any:
    """`actual`, with each float column's moments that are within 1e-6 of
    the recorded ones replaced by them: the comparison then forgives
    last-bit differences between CPUs, and its diff shows only the columns
    that moved."""
    if isinstance(recorded, dict) and set(recorded) == {"sum", "squares", "weighted"}:
        if pytest.approx(recorded, rel=1e-6, abs=1e-6) == actual:
            return recorded
        return actual
    if isinstance(recorded, dict) and isinstance(actual, dict):
        return {k: _close(v, recorded.get(k)) for k, v in actual.items()}
    return actual


def test_classic_market_matches_main():
    recorded = json.loads((ROOT / "tests" / "data" / "market_fingerprint.json").read_text())
    actual = fingerprint_market.fingerprint(CLASSIC_SMALL, fingerprint_market.SEEDS)
    assert _close(actual, recorded) == recorded


def test_realistic_market_matches_the_commit_before_the_economic_market():
    # Recorded on ba58242, before `common.py` was split out of `synthetic`.
    recorded = json.loads((ROOT / "tests" / "data" / "realistic_fingerprint.json").read_text())
    actual = fingerprint_market.fingerprint(REALISTIC_SMALL, fingerprint_market.SEEDS)
    assert _close(actual, recorded) == recorded
