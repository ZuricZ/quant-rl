"""Prints a fingerprint of the generator's output, to pin a market bit for bit.

Per seed: the SHA-256 of the full panel (visible and hidden periods) and of
the innovation frame, both as Arrow IPC bytes, and the ground truth's fields
that predate the realistic market. The same for three varied eval tasks,
whose markets are drawn by `synthetic.task_config` from the given config.

`tests/test_markets.py` compares `synthetic.CLASSIC` with the fingerprint in
`tests/data/market_fingerprint.json`, recorded before the realistic market
existed, so the classic market stays the one every earlier run used.

Usage:
    uv run python scripts/fingerprint_market.py > tests/data/market_fingerprint.json
"""

import dataclasses
import hashlib
import json
from typing import Any

import polars as pl

from quantenv.sources import synthetic

# Ground-truth fields of the classic market; later fields are not pinned.
TRUTH_FIELDS = (
    "real",
    "noise",
    "leaky",
    "planted_ic",
    "weights",
    "interaction",
    "interaction_weight",
    "ret_signal",
)

# Eval task indices whose varied markets are pinned: styles any, momentum
# and any again (index 5), so a past-return signal is covered.
EVAL_TASKS = (0, 1, 5)

# Hidden periods of the varied eval tasks, short to keep the test fast.
EVAL_HIDDEN = 500

# The market the fingerprint is recorded on: small, so the test is fast.
SMALL = {"n_assets": 50, "n_visible": 300, "n_hidden": 200}
SEEDS = [0, 1, 2]


def _digest(frame: pl.DataFrame) -> str:
    """SHA-256 of a frame's Arrow IPC bytes, in one chunk.

    The bytes depend on the chunk layout, which follows polars' thread
    count: the same values gave another digest on a machine with more or
    fewer cores. Rechunking first pins the values alone.
    """
    return hashlib.sha256(frame.rechunk().write_ipc(None).getvalue()).hexdigest()


def _market(seed: int, config: synthetic.Config) -> dict[str, Any]:
    """The fingerprint of one seed's full panel and ground truth."""
    syn = synthetic.generate(seed, config, hidden=True)
    truth = {name: getattr(syn.truth, name) for name in TRUTH_FIELDS}
    return {
        "panel": _digest(syn.panel.frame),
        "innovation": _digest(syn.innovation),
        # Through JSON, so tuples compare equal to the recorded lists.
        "truth": json.loads(json.dumps(truth)),
    }


def fingerprint(config: synthetic.Config, seeds: list[int]) -> dict[str, Any]:
    """The fingerprint of a market's seeds and of three varied eval tasks.

    Args:
        config: The market; also the base of the eval tasks' varied markets.
        seeds: Dataset seeds to fingerprint on `config` itself.

    Returns:
        A JSON-ready dict: per seed and per eval task, the panel and
        innovation digests and the ground truth.
    """
    out: dict[str, Any] = {"seeds": {str(s): _market(s, config) for s in seeds}}
    tasks = {}
    for index in EVAL_TASKS:
        seed = synthetic.dataset_seed(index, "fingerprint", "eval")
        variation = synthetic.variation_seed(index, "eval", seed)
        task = dataclasses.replace(
            synthetic.task_config(variation, config), n_hidden=EVAL_HIDDEN
        )
        tasks[str(index)] = _market(seed, task)
    out["eval_tasks"] = tasks
    return out


def small(config: synthetic.Config) -> synthetic.Config:
    """`config` shrunk to the fingerprint's market size."""
    return dataclasses.replace(config, **SMALL)


if __name__ == "__main__":
    print(json.dumps(fingerprint(small(synthetic.CLASSIC), SEEDS), indent=2))
