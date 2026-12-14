"""Calibrates the economic market (spec, Decision 37).

Three subcommands, each printing a line per task as it goes:

- ic-sharpe: the IC-to-Sharpe table. Per mix of active mechanisms (every
  subset of 2 to 4 of `economic.MECHANISMS`), the oracle's hidden net Sharpe
  (one backtest, without the checks) on train tasks of `--secret` whose
  market has that mix, against `Truth.oracle_ic`; fitted per mix as
  Sharpe = c IC through the origin. Markets that leave no room for noise
  are skipped and counted.
- realism: `realism.stylised_facts` of each eval task's hidden panel, a
  summary per fact over the tasks, and, if the realism file exists, the
  facts outside its ranges.
- truth: per eval task, each mechanism's proxy, as the oracle builds it
  (`economic.proxy_code`), its mean per-period Pearson IC on the hidden
  periods against the idiosyncratic return z (news, value, reversal) or
  the total return (factor momentum), and the oracle's against the total
  return; then per mechanism the measured IC regressed on
  `MechanismTruth.column_ic` over the tasks. Strengths are held steady
  (no drift, decay, death or birth), as the closed forms assume.

Task i of a split uses `synthetic.dataset_seed(i, secret, split)` and its
varied market (`synthetic.variation_seed`), as the tasksets do. Calibration
uses the public secret "calibration".

Usage:
    uv run python scripts/calibrate_economic.py ic-sharpe [--seeds 30]
        [--workers 3] [--out results/economic/ic_to_sharpe.csv] [--runs CSV]
    uv run python scripts/calibrate_economic.py realism [--tasks 30] [--out CSV]
    uv run python scripts/calibrate_economic.py truth [--tasks 30] [--out CSV]
"""

import argparse
import concurrent.futures
import dataclasses
import functools
import itertools
import time
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

import polars as pl

from quantenv import realism, scoring
from quantenv.alpha import compile_alpha
from quantenv.sources import economic, synthetic

SECRET = "calibration"
MIXES = tuple(
    mix for k in (2, 3, 4) for mix in itertools.combinations(economic.MECHANISMS, k)
)
REALISM_FILE = Path("results/economic/realism.json")
STEADY = {"life_mix": (("steady", 1.0),), "drift_sd": 0.0}


def task(
    index: int, secret: str, split: str, base: economic.Config
) -> tuple[int, economic.Config]:
    """A task's dataset seed and varied market, as the tasksets build them.

    Args:
        index: Task number within the split.
        secret: The taskset's secret.
        split: "train" or "eval".
        base: The market the variation starts from.

    Returns:
        The dataset seed and the task's generator parameters.
    """
    seed = synthetic.dataset_seed(index, secret, split)
    config = economic.task_config(synthetic.variation_seed(index, split, seed), base)
    return seed, config


def mix_of(truth: economic.Truth) -> tuple[str, ...]:
    """The market's active mechanisms, in `MECHANISMS` order."""
    return tuple(name for name, m in truth.mechanisms.items() if m.on)


def mix_tasks(
    n: int, secret: str, base: economic.Config
) -> tuple[dict[tuple[str, ...], list[int]], int]:
    """The first `n` train tasks of each mix, in index order.

    Args:
        n: Tasks per mix.
        secret: The taskset's secret.
        base: The market.

    Returns:
        Per mix, its task indices; and how many tasks were skipped because
        their market leaves no room for noise.
    """
    chosen: dict[tuple[str, ...], list[int]] = {mix: [] for mix in MIXES}
    skipped = 0
    for index in itertools.count():
        if all(len(v) == n for v in chosen.values()):
            return chosen, skipped
        seed, config = task(index, secret, "train", base)
        try:
            mix = mix_of(economic.ground_truth(seed, config))
        except ValueError:
            skipped += 1
            continue
        if len(chosen[mix]) < n:
            chosen[mix].append(index)
    raise AssertionError("unreachable")


def oracle_run(index: int, secret: str, split: str, base: economic.Config) -> dict:
    """The oracle's hidden performance on one task, without the checks.

    Args:
        index: Task number.
        secret: The taskset's secret.
        split: The split.
        base: The market.

    Returns:
        The task's shape, mix and `oracle_ic`, and the oracle's hidden net
        and gross Sharpe, turnover and rank IC.
    """
    seed, config = task(index, secret, split, base)
    truth = economic.ground_truth(seed, config)
    code = truth.oracle_code(config.schema, config.n_visible)
    hidden = functools.partial(synthetic.hidden_data, seed, config)
    performance = scoring.backtest(code, hidden)
    return {
        "mix": "+".join(mix_of(truth)),
        "task": index,
        "n_assets": config.n_assets,
        "n_visible": config.n_visible,
        "cost_bp": round(config.cost * 1e4, 1),
        "oracle_ic": truth.oracle_ic,
        "sharpe": performance.sharpe,
        "gross_sharpe": performance.gross_sharpe,
        "turnover": performance.turnover,
        "rank_ic": performance.ic,
    }


def run_parallel(
    work: Callable[[int], dict], indices: Iterable[int], workers: int
) -> pl.DataFrame:
    """Runs `work` on each index with `workers` threads (each scoring call
    runs in its own process), printing a line per task.

    Returns:
        One row per index.
    """
    started = time.monotonic()
    rows = []
    with concurrent.futures.ThreadPoolExecutor(workers) as pool:
        for row in pool.map(work, indices):
            rows.append(row)
            shown = {
                k: round(v, 4) if isinstance(v, float) else v for k, v in row.items()
            }
            print(f"[{time.monotonic() - started:6.0f}s] {shown}", flush=True)
    return pl.DataFrame(rows)


def fit_sharpe_per_ic(runs: pl.DataFrame) -> pl.DataFrame:
    """Per mix, the least-squares slope c of Sharpe = c IC through the
    origin, its standard error and the residuals' standard deviation.

    Args:
        runs: `oracle_run` rows.

    Returns:
        One row per mix: `mix`, `n`, `c`, `c_se`, `resid_sd`, and the
        median `oracle_ic` and `sharpe`.
    """
    x, y = pl.col("oracle_ic"), pl.col("sharpe")
    c = (x * y).sum() / (x * x).sum()
    resid_var = ((y - c * x) ** 2).sum() / (pl.len() - 1)
    return (
        runs.lazy()
        .group_by("mix")
        .agg(
            pl.len().alias("n"),
            c.alias("c"),
            (resid_var / (x * x).sum()).sqrt().alias("c_se"),
            resid_var.sqrt().alias("resid_sd"),
            x.median().alias("median_oracle_ic"),
            y.median().alias("median_sharpe"),
        )
        .sort("mix")
        .collect()
    )


def ic_sharpe(args: argparse.Namespace) -> None:
    base = synthetic.ECONOMIC
    chosen, skipped = mix_tasks(args.seeds, args.secret, base)
    print(f"{args.seeds} train tasks per mix; {skipped} skipped (no room)")
    order = [index for mix in MIXES for index in chosen[mix]]
    work = functools.partial(oracle_run, secret=args.secret, split="train", base=base)
    runs = run_parallel(work, order, args.workers)
    if args.runs:
        runs.write_csv(args.runs)
    table = fit_sharpe_per_ic(runs)
    table.write_csv(args.out)
    with pl.Config(tbl_rows=-1, tbl_cols=-1):
        print(table)


def facts_run(index: int, secret: str, base: economic.Config) -> dict:
    """The stylised facts of one eval task's hidden panel (`realism`)."""
    seed, config = task(index, secret, "eval", base)
    data = synthetic.hidden_data(seed, config)
    s = data.panel.schema
    facts = realism.stylised_facts(
        data.panel.frame, s.timestamp, s.asset, s.ret, volume="volume", group="industry"
    )
    return {"task": index, "n_assets": config.n_assets, **facts}


def realism_run(args: argparse.Namespace) -> None:
    work = functools.partial(facts_run, secret=args.secret, base=synthetic.ECONOMIC)
    facts = run_parallel(work, range(args.tasks), args.workers)
    if args.out:
        facts.write_csv(args.out)
    names = facts.drop("task", "n_assets").columns
    summary = (
        pl.concat(
            facts.select(getattr(pl.col(names), q)()).with_columns(
                pl.lit(q).alias("stat")
            )
            for q in ("min", "median", "max")
        )
        .unpivot(index="stat", variable_name="fact")
        .pivot("stat", index="fact")
    )
    if args.ranges.exists():
        ranges = realism.load_ranges(args.ranges)
        per_task = [
            realism.outside({k: row[k] for k in names}, ranges)
            for row in facts.iter_rows(named=True)
        ]
        summary = summary.with_columns(
            pl.col("fact")
            .replace_strict({k: v[0] for k, v in ranges.items()}, default=None)
            .alias("low"),
            pl.col("fact")
            .replace_strict({k: v[1] for k, v in ranges.items()}, default=None)
            .alias("high"),
            pl.col("fact")
            .replace_strict({k: sum(k in o for o in per_task) for k in names})
            .alias("tasks_outside"),
        )
    else:
        print(f"{args.ranges} does not exist: no ranges to compare with")
    with pl.Config(tbl_rows=-1, tbl_cols=-1):
        print(summary)


def _period_ics(
    frame: pl.LazyFrame, ts: str, pairs: dict[str, tuple[str, str]]
) -> dict[str, tuple[float, float]]:
    """Per pair name, the mean and standard error over timestamps of the
    per-timestamp Pearson correlation of its two columns."""
    stats = (
        frame.group_by(ts)
        .agg(pl.corr(x, y).alias(name) for name, (x, y) in pairs.items())
        .select(
            *(pl.col(name).mean().alias(name) for name in pairs),
            *(
                (pl.col(name).std() / pl.len().sqrt()).alias(f"{name}_se")
                for name in pairs
            ),
        )
        .collect()
        .row(0, named=True)
    )
    return {name: (stats[name], stats[f"{name}_se"]) for name in pairs}


def truth_run(index: int, secret: str, base: economic.Config) -> list[dict]:
    """Each mechanism's measured column IC and the oracle's on one eval task,
    strengths steady.

    Args:
        index: Task number.
        secret: The taskset's secret.
        base: The market.

    Returns:
        One row per mechanism that has a proxy, and one for the oracle
        (`mechanism` "oracle", closed form `oracle_ic`), each with the
        closed form (`closed`), the measured mean Pearson IC and its
        standard error, and for the oracle also its mean rank IC.
    """
    seed, config = task(index, secret, "eval", base)
    config = dataclasses.replace(config, **STEADY)
    market = economic.generate(seed, config, hidden=True)
    truth, panel = market.truth, market.panel
    s = panel.schema
    names = [
        k
        for k, m in truth.mechanisms.items()
        if k not in ("news", "value") or m.columns
    ]
    proxies = compile_alpha(economic.proxy_code(truth, s, names))().features(
        panel.observable
    )
    oracle_code = truth.oracle_code(s, config.n_visible)
    oracle = compile_alpha(oracle_code)()
    prediction = oracle.predict(oracle.features(panel.observable))
    frame = (
        proxies.select(s.timestamp, *map(economic.oracle_column, names))
        .with_columns(
            market.states.get_column(economic.Z),
            panel.frame.get_column(s.target),
            prediction.alias("_oracle"),
        )
        .lazy()
        .filter(pl.col(s.timestamp) >= market.hidden_start)
        .drop_nulls(s.target)
    )
    against = {k: economic.Z for k in economic.MECHANISMS[:3]}
    pairs = {
        k: (economic.oracle_column(k), against.get(k, s.target)) for k in names
    } | {"oracle": ("_oracle", s.target)}
    ics = _period_ics(frame, s.timestamp, pairs)
    rank = (
        frame.group_by(s.timestamp)
        .agg(pl.corr("_oracle", s.target, method="spearman"))
        .select(pl.col("_oracle").mean())
        .collect()
        .item()
    )
    closed = {k: m.column_ic for k, m in truth.mechanisms.items()}
    return [
        {
            "task": index,
            "mechanism": name,
            "on": name == "oracle" or truth.mechanisms[name].on,
            "sign": 1.0 if name == "oracle" else truth.mechanisms[name].sign,
            "closed": truth.oracle_ic if name == "oracle" else closed[name],
            "measured": ics[name][0],
            "se": ics[name][1],
            "rank_ic": rank if name == "oracle" else None,
        }
        for name in pairs
    ]


def regression(rows: pl.DataFrame) -> pl.DataFrame:
    """Per mechanism, the measured IC regressed on the closed form: slope
    and intercept with their standard errors, and each's distance from 1
    and 0 in standard errors. The measured IC is signed as the mechanism's
    `sign` (column ICs of news, value and factor momentum are magnitudes).

    Args:
        rows: `truth_run` rows.

    Returns:
        One row per mechanism.
    """
    x = pl.col("closed")
    y = pl.col("measured") * pl.when(pl.col("mechanism") == "reversal").then(
        1.0
    ).otherwise(pl.col("sign"))
    sxx = ((x - x.mean()) ** 2).sum()
    slope = ((x - x.mean()) * (y - y.mean())).sum() / sxx
    intercept = y.mean() - slope * x.mean()
    s2 = ((y - intercept - slope * x) ** 2).sum() / (pl.len() - 2)
    return (
        rows.lazy()
        .group_by("mechanism")
        .agg(
            pl.len().alias("n"),
            pl.col("on").sum().alias("on"),
            slope.alias("slope"),
            (s2 / sxx).sqrt().alias("slope_se"),
            intercept.alias("intercept"),
            (s2 * (1 / pl.len() + x.mean() ** 2 / sxx)).sqrt().alias("intercept_se"),
            (y - x).mean().alias("mean_gap"),
            y.mean().alias("mean_measured"),
            x.mean().alias("mean_closed"),
        )
        .with_columns(
            ((pl.col("slope") - 1) / pl.col("slope_se")).alias("slope_z"),
            (pl.col("intercept") / pl.col("intercept_se")).alias("intercept_z"),
        )
        .sort("mechanism")
        .collect()
    )


def truth(args: argparse.Namespace) -> None:
    def work(index: int) -> dict[str, Any]:
        rows = truth_run(index, args.secret, synthetic.ECONOMIC)
        return {"task": index, "rows": rows}

    started = time.monotonic()
    rows = []
    with concurrent.futures.ThreadPoolExecutor(args.workers) as pool:
        for done in pool.map(work, range(args.tasks)):
            rows.extend(done["rows"])
            shown = {
                r["mechanism"]: (round(r["closed"], 4), round(r["measured"], 4))
                for r in done["rows"]
            }
            print(
                f"[{time.monotonic() - started:6.0f}s] task {done['task']}: {shown}",
                flush=True,
            )
    frame = pl.DataFrame(rows)
    if args.out:
        frame.write_csv(args.out)
    with pl.Config(tbl_rows=-1, tbl_cols=-1):
        print(regression(frame))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)

    sweep = commands.add_parser(
        "ic-sharpe", help="fit the oracle's net Sharpe per unit IC, per mix"
    )
    sweep.add_argument("--seeds", type=int, default=30, help="train tasks per mix")
    sweep.add_argument(
        "--out",
        default="results/economic/ic_to_sharpe.csv",
        help="the fitted table",
    )
    sweep.add_argument("--runs", help="write the per-task runs to this CSV")
    sweep.set_defaults(run=ic_sharpe)

    facts = commands.add_parser(
        "realism", help="stylised facts of the eval tasks' hidden panels"
    )
    facts.add_argument("--tasks", type=int, default=30, help="eval tasks 0..N-1")
    facts.add_argument("--out", help="write the per-task facts to this CSV")
    facts.add_argument(
        "--ranges", type=Path, default=REALISM_FILE, help="the real-data ranges"
    )
    facts.set_defaults(run=realism_run)

    pooled = commands.add_parser(
        "truth", help="measured against closed-form column ICs, pooled"
    )
    pooled.add_argument("--tasks", type=int, default=30, help="eval tasks 0..N-1")
    pooled.add_argument("--out", help="write the per-task measurements to this CSV")
    pooled.set_defaults(run=truth)

    for command in (sweep, facts, pooled):
        command.add_argument("--secret", default=SECRET, help="the taskset's secret")
        command.add_argument("--workers", type=int, default=3, help="tasks in parallel")
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
