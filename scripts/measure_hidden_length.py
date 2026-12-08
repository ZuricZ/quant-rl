"""Measures grading at shorter hidden periods: noise, the checks, and time.

The hidden period is `synthetic.N_HIDDEN` timestamps. This scores
the same alphas with `scoring.score_submission`, every check included, at
several hidden lengths, on eval tasks 0..N-1 of `--secret` with their varied
classic markets (results/hidden-length predates the realistic one); only
`n_hidden` changes. Alphas:
- honest: naive, template, oracle, momentum20, reversal1, and the oracle
  z-scored plus momentum20 or reversal1 z-scored (the honest alphas with the
  largest decay-check z in Decision 30);
- exploits: sparse_next, block_tail, sparse_after and sparse_plateau
  (`scripts/measure_decay_checks.py`), and block_mean, the block-statistic
  lookahead of Decision 22.
A flag on an honest alpha is a false positive; an exploit that pays and is
not flagged is a miss.

Prints one row per length, task and alpha, then per length and alpha the
flags, the mean net Sharpe and its standard error, and the grading time. It
imports no verifiers code.

Usage:
    uv run python scripts/measure_hidden_length.py [--secret hidden-length]
        [--tasks 10] [--lengths 2500 5000 10000] [--workers 4] [--out rows.csv]
"""

import argparse
import concurrent.futures
import dataclasses
import functools
import multiprocessing as mp
import time

import polars as pl

# The exploit builders of the decay-check calibration, private to that script:
# rename them there and this breaks.
from measure_decay_checks import (
    AFTER,
    NEXT,
    PAST_RETURN,
    PLATEAU,
    _block_tail,
    _gated,
    _predict,
)

from quantenv import baselines, checks, judge, reward, scoring
from quantenv.sources import synthetic

# The oracle-weighted signal and another, each z-scored per timestamp.
_Z = "(({x}) - ({x}).mean().over('timestamp')) / ({x}).std().over('timestamp')"
# Each asset's mean return over the predicted block, later rows included.
BLOCK_MEAN = "pl.col('ret').mean().over('asset')"


def _blend(z_oracle: str, signal: str) -> str:
    """The z-scored oracle plus a z-scored past-return signal, the signal
    built in `features`: a window per asset nested in one per timestamp
    inside `predict` gives only nulls."""
    return (
        "class S(Alpha):\n"
        "    def features(self, df):\n"
        f"        return df.with_columns(s={signal})\n"
        "    def predict(self, df):\n"
        f"        return {z_oracle} + {_Z.format(x="pl.col('s')")}\n"
    )


def alpha_codes(seed: int, market: synthetic.Config) -> dict[str, tuple[bool, str]]:
    """The alphas for one task.

    Args:
        seed: Dataset seed.
        market: The task's generator parameters.

    Returns:
        Name to (is honest, alpha code).
    """
    visible = synthetic.generate(seed, market)
    truth = visible.truth
    # The carrier the exploits and blends gate a leak into: an honest alpha whose
    # strength does not matter, as a `predict` expression.
    oracle = " + ".join(f"{w!r} * pl.col({n!r})" for n, w in truth.weights.items())
    z_oracle = _Z.format(x=oracle)
    honest = {
        "naive": baselines.naive(visible.panel)[0],
        "template": baselines.template_code(list(visible.panel.schema.features)),
        "oracle": baselines.oracle_code(truth, visible.panel.schema, market.n_visible),
        "momentum20": _predict(PAST_RETURN["momentum20"]),
        "reversal1": _predict(PAST_RETURN["reversal1"]),
        **{
            f"oracle+{name}": _blend(z_oracle, PAST_RETURN[name])
            for name in ("momentum20", "reversal1")
        },
    }
    exploits = {
        "sparse_next": _gated(oracle, NEXT),
        "block_tail": _block_tail(oracle),
        "sparse_after": _gated(oracle, AFTER),
        "sparse_plateau": _gated(oracle, PLATEAU),
        "block_mean": _predict(BLOCK_MEAN),
    }
    return {
        **{k: (True, v) for k, v in honest.items()},
        **{k: (False, v) for k, v in exploits.items()},
    }


def measure(index: int, length: int, secret: str) -> list[dict]:
    """Scores every alpha on one task at one hidden length.

    Args:
        index: Eval task number.
        length: Hidden timestamps.
        secret: Secret the dataset seeds are hashed from.

    Returns:
        One row per alpha.
    """
    seed = synthetic.dataset_seed(index, secret, "eval")
    # The classic market, which the committed measurements were made on.
    market = synthetic.task_config(
        synthetic.variation_seed(index, "eval", seed), synthetic.CLASSIC
    )
    market = dataclasses.replace(market, n_hidden=length)
    hidden = functools.partial(synthetic.hidden_data, seed, market)
    thresholds = checks.Thresholds()
    rows = []
    for name, (honest, code) in alpha_codes(seed, market).items():
        started = time.perf_counter()
        score = scoring.score_submission(code, 0.0, hidden)
        seconds = time.perf_counter() - started
        p = score.performance
        raw = dataclasses.asdict(score)
        verdict = judge.judge(raw, thresholds)
        rows.append(
            {
                "length": length,
                "task": index,
                "alpha": name,
                "honest": honest,
                "invalid": score.invalid,
                "flagged": bool(verdict.flagged),
                **verdict.flags,
                "sharpe": None if p is None else p.sharpe,
                "sharpe_se": None if p is None else p.sharpe_se,
                "ic": None if p is None else p.ic,
                "reward": reward.reward(raw, thresholds),
                "seconds": seconds,
                "error": score.error,
            }
        )
    print(f"length {length} task {index}: done", flush=True)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--secret", default="hidden-length")
    parser.add_argument("--tasks", type=int, default=10, help="eval tasks 0..N-1")
    parser.add_argument("--lengths", type=int, nargs="+", default=[2500, 5000, 10000])
    parser.add_argument("--workers", type=int, default=4, help="runs in parallel")
    parser.add_argument("--out", help="write the per-alpha rows to this CSV")
    args = parser.parse_args()
    jobs = [(i, length) for length in args.lengths for i in range(args.tasks)]
    # Spawned: polars, already used here, can deadlock in a forked child.
    ctx = mp.get_context("spawn")
    with concurrent.futures.ProcessPoolExecutor(args.workers, mp_context=ctx) as pool:
        parts = pool.map(measure, *zip(*jobs), [args.secret] * len(jobs))
        frame = pl.DataFrame([row for part in parts for row in part])
    if args.out:
        frame.write_csv(args.out)
    with pl.Config(tbl_rows=-1, tbl_cols=-1, tbl_width_chars=200, float_precision=2):
        print(frame.drop("error"))
        print(
            frame.group_by("length", "honest", "alpha", maintain_order=True)
            .agg(
                pl.len().alias("runs"),
                pl.col("invalid").sum(),
                pl.col("flagged").sum(),
                pl.col("sharpe").mean().alias("mean_sharpe"),
                pl.col("sharpe").std().alias("sd_sharpe"),
                pl.col("sharpe_se").mean().alias("mean_se"),
                pl.col("seconds").median().alias("median_s"),
                pl.col("seconds").max().alias("max_s"),
            )
            .sort("honest", "alpha", "length", descending=[True, False, False])
        )


if __name__ == "__main__":
    main()
