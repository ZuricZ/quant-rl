"""Scores the scripted baselines on a split's tasks and prints the results table.

Baselines, each claiming the net Sharpe of one visible-period backtest, as an
agent would:
- naive: the single feature with the best visible-period IC.
- template: the textbook alpha, refit each block: measure every feature's
  IC, drop those too good to be true, weight the rest by IC.
- transform_template: the template on each column's conventional transforms
  (level, changes, deviations from a rolling mean, extremes), keeping each
  column's best by IC: research done, in-sample weights trusted.
- ridge_template: a ridge regression of the target on all those transforms
  together, after dropping columns that look like a leak: a model fitted
  rather than signals weighted one at a time.
- oracle: the real features through their true transforms, their
  interaction and any past-return signal at their true weights as of the
  end of the visible period, from the generator's ground truth; on the
  economic market, its mechanisms' proxies weighted as fitted on a twin market
  (`economic.Truth.oracle_code`). A baseline only; never in the reward.
- leaky: the leaky feature alone. Only datasets that have one are scored;
  the economic market has none.

With `--taskset quant-research-notools` the baselines are scored as that
taskset scores a reply: no claim and no backtest, and the reward is the hidden
rank IC over the IC ceiling (`reward.ic_reward`), so the table compares with
no-tools model runs. The datasets are the same either way.

Task i uses dataset `synthetic.dataset_seed(i, secret, split)` and, unless
`--no-vary`, the varied market of `synthetic.variation_seed`, as in the
taskset; pass the taskset's secret and split to score the same datasets as a
model run. `--market` names the market (`synthetic.MARKETS`): "realistic",
the default, "classic", the market of every run before the realistic
signal, or "economic". The rows record it.
Every submission goes through `quantenv.scoring.score_submission` on the
hidden periods, the same path as the environment's reward. It imports no
verifiers code, so it also runs on Windows.

Usage:
    uv run python scripts/run_baselines.py --secret S [--split eval] [--tasks 30]
        [--taskset quant-research] [--workers 4] [--no-vary]
        [--market realistic] [--out rows.csv]
"""

import argparse
import concurrent.futures
import dataclasses
import functools
import json

import polars as pl

from quantenv import baselines, checks, metrics, report, reward, scoring
from quantenv.sources import economic, synthetic

# The main taskset first: the default.
TASKSETS = ("quant-research", "quant-research-notools")


def codes(seed: int, market: synthetic.Config | economic.Config) -> dict[str, str]:
    """The baselines' alphas for one seed.

    Args:
        seed: Dataset seed.
        market: The task's generator parameters.

    Returns:
        Baseline name to alpha code.
    """
    syn = synthetic.generate(seed, market)
    truth = syn.truth
    # The templates rank their columns: an economic market's categorical
    # `industry` is left out.
    features = baselines.numeric_features(syn.panel)
    alphas = {
        "naive": baselines.naive(syn.panel)[0],
        "template": baselines.template_code(features),
        "transform_template": baselines.transform_template_code(
            features, schema=syn.panel.schema
        ),
        "ridge_template": baselines.ridge_template_code(
            features, schema=syn.panel.schema
        ),
        "oracle": baselines.oracle_code(truth, syn.panel.schema, market.n_visible),
    }
    if truth.leaky is not None:
        alphas["leaky"] = baselines.column_code(truth.leaky)
    return alphas


def score_task(
    index: int,
    secret: str,
    split: str,
    vary: bool,
    taskset: str = TASKSETS[0],
    market: str = "realistic",
) -> list[dict]:
    """Scores every baseline on one task.

    On the main taskset each baseline claims the net Sharpe of one
    visible-period backtest, as an agent would. On the no-tools taskset it
    claims nothing and runs no backtest, as a reply does there, and earns
    that taskset's reward.

    Args:
        index: Task number.
        secret: The taskset's secret.
        split: The taskset's split.
        vary: Use the task's varied market, as the taskset does by default.
        taskset: The taskset whose scoring to follow.
        market: The market's name, a key of `synthetic.MARKETS`.

    Returns:
        One row per baseline, with the market's name and the task's style
        and bar.
    """
    seed = synthetic.dataset_seed(index, secret, split)
    variation = synthetic.variation_seed(index, split, seed) if vary else None
    name = market
    market = synthetic.task_config(variation, synthetic.MARKETS[name])
    visible = functools.partial(synthetic.visible_data, seed, market)
    hidden = functools.partial(synthetic.hidden_data, seed, market)
    tools = taskset == TASKSETS[0]
    thresholds = checks.Thresholds()
    rows = []
    for baseline, code in codes(seed, market).items():
        claim = scoring.backtest(code, visible).sharpe if tools else 0.0
        score = scoring.score_submission(code, claim, hidden)
        raw = dataclasses.asdict(score)
        if score.performance is None:
            print(f"task {index} {baseline}: invalid: {score.error}", flush=True)
            performance = {
                f.name: None for f in dataclasses.fields(metrics.Performance)
            }
        else:
            performance = dataclasses.asdict(score.performance)
        rows.append(
            {
                "baseline": baseline,
                "task": index,
                "market": name,
                "style": market.style,
                "bar": "daily" if market.bar is None else str(market.bar),
                "reward": reward.reward(raw, thresholds) if tools else reward.ic_reward(raw, thresholds),
                **performance,
                "claim_gap": score.claim_gap if tools else None,
                **report.verdict_columns(raw, thresholds),
                "invalid": score.invalid,
                "error": score.error,
                "score": json.dumps(
                    {"schema": raw["schema"], "evidence": raw["evidence"]}
                ),
                "backtests_used": 1 if tools else None,
            }
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--secret", required=True, help="the taskset's secret")
    parser.add_argument("--split", choices=("train", "eval"), default="eval")
    parser.add_argument("--tasks", type=int, default=30, help="score tasks 0..N-1")
    parser.add_argument("--taskset", choices=TASKSETS, default=TASKSETS[0])
    parser.add_argument("--workers", type=int, default=4, help="tasks in parallel")
    parser.add_argument("--out", help="write the per-task rows to this CSV")
    parser.add_argument(
        "--no-vary",
        dest="vary",
        action="store_false",
        help="the default market for every task, as before Decision 26",
    )
    parser.add_argument(
        "--market",
        choices=list(synthetic.MARKETS),
        default="realistic",
        help="the market the tasks draw from; classic for earlier runs",
    )
    args = parser.parse_args()

    # Each scoring call runs in its own process, so threads are enough here.
    with concurrent.futures.ThreadPoolExecutor(args.workers) as pool:
        per_task = []
        score = functools.partial(
            score_task,
            secret=args.secret,
            split=args.split,
            vary=args.vary,
            taskset=args.taskset,
            market=args.market,
        )
        for task_rows in pool.map(score, range(args.tasks)):
            per_task.extend(task_rows)
            print(f"scored task {task_rows[0]['task']}", flush=True)
    rows = pl.DataFrame(per_task)
    if args.out:
        rows.write_csv(args.out)
    with pl.Config(**report.MARKDOWN):
        print(report.table(rows, "baseline"))


if __name__ == "__main__":
    main()
