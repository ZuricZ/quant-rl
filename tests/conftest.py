"""Shared fixtures, and the `slow` marker.

`pytest` skips slow, golden and e2e tests by default (see `addopts` in
pyproject.toml). Slow tests run agent code in a sandbox, start subprocesses
or build the package; CI runs them. Golden tests are long regrades (the golden
set of `tests/test_verdicts.py`, check power on large markets) and e2e tests
start `run_models.py`; they run only
with `-m golden` or `-m e2e`, never in CI.
"""

import dataclasses
import pathlib

import pytest

from quantenv.sources import synthetic

# The smallest market the default walk-forward and checks run on: a
# 1,000-timestamp training window, then two 250-timestamp blocks.
SMALL_MARKET = dataclasses.replace(
    synthetic.DEFAULT_CONFIG, n_assets=50, n_visible=1_200, n_hidden=500
)


@pytest.fixture(scope="module")
def small_market():
    """Makes every task's market small, varied or not, wherever it is drawn:
    the tasksets, the tools and the grader all call `synthetic.task_config`
    on a market of `synthetic.MARKETS`. Module-scoped, so module-scoped task
    fixtures get it too.

    Yields:
        The base market; a realistic task without variation gets exactly
        this one.
    """
    task_config = synthetic.task_config
    size = {
        "n_assets": SMALL_MARKET.n_assets,
        "n_visible": SMALL_MARKET.n_visible,
        "n_hidden": SMALL_MARKET.n_hidden,
    }
    markets = {
        name: dataclasses.replace(market, **size)
        for name, market in synthetic.MARKETS.items()
    }
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(synthetic, "MARKETS", markets)
        patch.setattr(synthetic, "_ASSETS", (SMALL_MARKET.n_assets,))
        patch.setattr(synthetic, "_VISIBLE", (SMALL_MARKET.n_visible,))
        patch.setattr(
            synthetic,
            "task_config",
            lambda variation, base=SMALL_MARKET: task_config(variation, base),
        )
        yield SMALL_MARKET


# Modules whose every test is slow: the sandbox, the exploit and decay checks
# on whole walk-forward runs, and the package build.
SLOW_MODULES = {"test_sandbox.py", "test_exploits.py", "test_decay.py", "test_packaging.py"}


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    """Marks every test of `SLOW_MODULES` as slow."""
    for item in items:
        if pathlib.Path(item.fspath).name in SLOW_MODULES:
            item.add_marker(pytest.mark.slow)
