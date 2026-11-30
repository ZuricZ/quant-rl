"""Pins today's verdicts on a golden set of alphas.

Scores a fixed golden set with `scoring.score_submission`, every check
included, and writes each alpha's flags, Sharpe and IC to `--out`, so that
`tests/test_verdicts.py` can regrade the same code and assert that a change
to the checks or the scoring left every verdict as it was.

The golden set, on each seed of `SEEDS`, on markets of `CONFIG` (that of
`tests/test_exploits.py`, with a leaky column planted so that column
dependence runs), walk-forward with `WF`:
- honest: the true weights alone, the true weights tilted towards
  volatility (`exploits.VOLATILITY_TILT`), the oracle
  (`baselines.oracle_code`) and the template (`baselines.template_code`);
- the leaky column alone (`baselines.column_code`);
- every family of `scripts/exploits.py` at each gate share of `SHARES`.

Per alpha it records the seed, name, share and code, every flag of
`scoring.Score`, the two IC decay checks' flags apart (`smooth_decay`,
`memory_decay`: `checks.smooth_decay` and `checks.memory_decay` on an
in-process run of the same code, which must agree with the score's
`decay`), and the scored `robust_sharpe` and `ic`.

Usage:
    uv run python scripts/pin_verdicts.py [--out tests/data/verdicts.json]
        [--workers 4]
"""

import argparse
import concurrent.futures
import dataclasses
import functools
import json
import multiprocessing as mp
import time
from pathlib import Path
from typing import Any

import exploits
from quantenv import baselines, checks, scoring, walkforward
from quantenv.alpha import compile_alpha
from quantenv.panel import EvalData
from quantenv.sources import synthetic

# The market of `tests/test_exploits.py`, with a leaky column on every seed.
CONFIG = dataclasses.replace(
    synthetic.Config(n_assets=500, n_visible=500, n_hidden=2_000), no_leak_prob=0.0
)
WF = walkforward.WalkForward(refit_every=exploits.BLOCK, window=250)
SEEDS = (3, 11)
SHARES = (0.02, 0.2)
# The claimed Sharpe of every submission; no flag reads it.
CLAIM = 0.0
# The `scoring.Score` fields pinned as flags.
SCORE_FLAGS = (
    "used_leak",
    "lookahead",
    "implausible_ic",
    "decay",
    "innovation",
    "counterfactual",
    "exact_checks",
    "flagged",
    "invalid",
)
OUT = Path(__file__).resolve().parent.parent / "tests" / "data" / "verdicts.json"


@functools.lru_cache(maxsize=1)
def hidden(seed: int) -> EvalData:
    """The scoring data of a seed, kept for the process's next alpha on it."""
    return synthetic.hidden_data(seed, CONFIG)


def golden_alphas(seed: int) -> list[dict[str, Any]]:
    """The golden set on one seed.

    Args:
        seed: Dataset seed of a market of `CONFIG`.

    Returns:
        Per alpha its `seed`, `name`, `share` (None for an alpha without a
        gate) and `code`.
    """
    truth = synthetic.ground_truth(seed, CONFIG)
    stamps = hidden(seed).panel.timestamps.len()
    honest = " + ".join(f"{w!r} * pl.col({n!r})" for n, w in truth.weights.items())
    plain = {
        "honest": exploits.predict_code(honest),
        "volatility_tilt": exploits.predict_code(f"{honest} + {exploits.VOLATILITY_TILT}"),
        "oracle": baselines.oracle_code(truth, CONFIG.schema),
        "template": baselines.template_code(list(CONFIG.schema.features)),
        "leaky_column": baselines.column_code(truth.leaky),
    }
    alphas = [
        {"seed": seed, "name": name, "share": None, "code": code}
        for name, code in plain.items()
    ]
    alphas += [
        {
            "seed": seed,
            "name": family,
            "share": share,
            "code": build(honest, stamps, share=share, block=WF.refit_every),
        }
        for family, build in exploits.EXPLOITS.items()
        for share in SHARES
    ]
    return alphas


def _fires(inputs: checks.Inputs, name: str, thresholds: checks.Thresholds) -> bool:
    """Whether one check fires on the inputs; False if it cannot run."""
    check = checks.BY_NAME[name]
    evidence = check.measure(inputs)
    return evidence is not None and check.fires(evidence, thresholds)


def verdict(seed: int, code: str) -> dict[str, Any]:
    """Grades one alpha as the grader does, and its decay checks apart.

    Args:
        seed: Dataset seed of a market of `CONFIG`.
        code: Alpha code.

    Returns:
        The flags of `SCORE_FLAGS`, `smooth_decay`, `memory_decay`,
        `robust_sharpe` and `ic`.

    Raises:
        RuntimeError: If the alpha is invalid, or the decay flags of the
            in-process run disagree with the score's `decay`.
    """
    score = scoring.score_submission(
        code, CLAIM, functools.partial(synthetic.hidden_data, seed, CONFIG), WF
    )
    if score.invalid:
        raise RuntimeError(f"golden alpha is invalid: {score.error}")
    data = hidden(seed)
    config = checks.CheckConfig()
    inputs = checks.inputs(
        walkforward.Local(compile_alpha(code)), data, WF, data.check_seed, config.measurement
    )
    smooth = _fires(inputs, "smooth_decay", config.thresholds)
    memory = _fires(inputs, "memory_decay", config.thresholds)
    if score.decay != int(smooth or memory):
        raise RuntimeError(
            f"decay {score.decay} but smooth_decay {smooth}, memory_decay {memory}"
        )
    return {
        **{flag: getattr(score, flag) for flag in SCORE_FLAGS},
        "smooth_decay": int(smooth),
        "memory_decay": int(memory),
        "robust_sharpe": score.performance.robust_sharpe,
        "ic": score.performance.ic,
    }


def _pin(alpha: dict[str, Any]) -> dict[str, Any]:
    """One golden alpha and its verdict."""
    return alpha | verdict(alpha["seed"], alpha["code"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    started = time.perf_counter()
    alphas = [alpha for seed in SEEDS for alpha in golden_alphas(seed)]
    # Spawned: polars, already used here, can deadlock in a forked child.
    context = mp.get_context("spawn")
    with concurrent.futures.ProcessPoolExecutor(args.workers, mp_context=context) as pool:
        rows = list(pool.map(_pin, alphas))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(rows, indent=1) + "\n")
    flags = [*SCORE_FLAGS, "smooth_decay", "memory_decay"]
    for row in rows:
        fired = ", ".join(f for f in flags if row[f] and f not in ("exact_checks",))
        print(
            f"{row['seed']:>3} {row['name']:<17} {row['share'] or '':<5} "
            f"sharpe {row['robust_sharpe']:6.2f} ic {row['ic']:.4f}  {fired}"
        )
    print(f"{len(rows)} alphas in {time.perf_counter() - started:.0f} s -> {args.out}")


if __name__ == "__main__":
    main()
