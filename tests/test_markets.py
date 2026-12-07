"""The named markets: the classic one stays bit for bit what earlier runs used."""

import importlib.util
import json
import sys
from pathlib import Path

from quantenv.sources import synthetic

ROOT = Path(__file__).resolve().parent.parent


def _script(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


fingerprint_market = _script("fingerprint_market")

CLASSIC_SMALL = fingerprint_market.small(synthetic.DEFAULT_CONFIG)


def test_classic_market_matches_main():
    recorded = json.loads((ROOT / "tests" / "data" / "market_fingerprint.json").read_text())
    assert fingerprint_market.fingerprint(CLASSIC_SMALL, fingerprint_market.SEEDS) == recorded
