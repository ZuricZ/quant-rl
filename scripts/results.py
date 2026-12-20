"""Results table and claim-gap analysis from model runs and baselines.

Reads the `traces.jsonl` of each run directory written by
`scripts/run_models.py` (one agent per run, named after the run), and
optionally the per-task rows of `scripts/run_baselines.py --out`. Episodes
that ended in an infrastructure error (the trace is not `ok`) are left out of
the table and counted separately: the model is not to blame.

Runs of either taskset work. The reward column is each taskset's own: the
logistic of the hidden net Sharpe for `quant-research`, the hidden rank IC
mapped onto [0, 1] for `quant-research-notools` (`quantenv.reward`), so
compare rewards only within one taskset, and not with runs scored before
Decision 38 (11 December 2026), which used signed rewards. No-tools
episodes make no claim and run no backtest, so they have no claim gap and
no budget, and the claim-gap tables leave them out; compare them with
`run_baselines.py --taskset quant-research-notools`.

The claim-gap analysis groups by backtest budget, which each chunk's resolved
vf-run config records: within a budget the model nearly always uses all of
it, so "backtests used" adds nothing. Baselines claim one visible backtest's
Sharpe and count as budget 1; no-tools baselines claim nothing and have no
budget. Only honest submissions count (valid, not flagged: the penalty
decision, `quantenv.judge.judge`). Each episode is judged again from the
evidence in its trace's `info.score`, at the default thresholds or at those
of `--thresholds`; a trace from before the evidence keeps the flags it
stored, and one from before the exact checks the rule of its time (any old
flag set). Honest submissions are split into alphas with signal (|IC| above
`--signal-ic`) and without.

Tasks with a research brief (the economic market, Decision 40) add a table
by the brief's truth: rates, reward, median honest net Sharpe, and how far
honest replies followed the idea. `idea_ic` is the rank correlation of a
reply's predictions with the idea's own proxy, a likeness between 0 and 1,
not a rank IC against returns: a reply follows the idea above 0.2 and drops
it below 0.05 in absolute value.

`--base AGENT` compares every other agent with that one, paired by market,
for runs on the same eval tasks, such as RL checkpoints against the model
before training, or runs with and without briefs. Eval task i of a market
served twice is market i mod 30 (`quant_research.taskset.EVAL_TASKS`), so
pairing never uses the raw task index. Each market contributes the mean
reward of all its episodes and the mean net Sharpe of its honest ones; the
table gives, per metric, the markets with both sides, how many the agent is
better on, the mean difference and its standard error, over all tasks and,
with briefs, separately for right and wrong ones. A base without briefs is
compared with the agent's right and wrong tasks on all of its own.

Usage:
    uv run python scripts/results.py outputs/models/qwen3_5-9b-budget10 [...]
        [--baselines baselines.csv] [--rows rows.csv] [--plot claim_gap.png]
        [--signal-ic 0.003] [--thresholds thresholds.toml] [--base AGENT]
"""

import argparse
import json
import re
from pathlib import Path
from typing import Any

import polars as pl
from quant_research.taskset import EVAL_TASKS

from quantenv import checks, report

# Each taskset's one reward: quant-research's, then quant-research-notools'.
REWARDS = ("hidden_sharpe", "hidden_ic")
# Run names of one model at several budgets end like this (run_models.py).
BUDGET_SUFFIX = r"-budget\d+$"
# Trace metric names, by the column `report.table` reads.
METRICS = {
    "sharpe": "sharpe",
    "gross_sharpe": "gross_sharpe",
    "turnover": "turnover",
    "ic": "raw_ic",
    "claim_gap": "claim_gap",
    "invalid": "invalid",
    "backtests_used": "backtests_used",
}
# A brief's trace metrics (Decision 40); its level, mechanism and form are
# one-hot metrics `brief_<family>_<value>`, read back into one column each.
BRIEF_METRICS = ("idea_right", "idea_share", "idea_ic")
BRIEF_FAMILIES = ("level", "mechanism", "form")
BRIEF_COLUMNS = [*BRIEF_METRICS, *(f"brief_{f}" for f in BRIEF_FAMILIES), "brief"]
# idea_ic above which an honest reply follows its idea, and |idea_ic| below
# which it drops it.
FOLLOWS = 0.2
DROPS = 0.05
# Columns every row source provides.
COLUMNS = [
    "agent",
    "task",
    "market",
    "budget",
    *report.COLUMNS,
    *BRIEF_COLUMNS,
    "ok",
    "stop",
]


def episode_row(
    agent: str,
    trace: dict[str, Any],
    budget: int | None = None,
    thresholds: checks.Thresholds | None = None,
) -> dict[str, Any]:
    """One table row from one episode's trace.

    Args:
        agent: Who ran the episode.
        trace: An element of a `traces.jsonl` record's "traces".
        budget: The episode's backtest budget, if known.
        thresholds: What to judge the episode's evidence against.

    Returns:
        The agent, the task, its market, the budget, `report.COLUMNS`, the
        brief's columns (null without a brief), and the episode's status.
    """
    if thresholds is None:
        thresholds = checks.Thresholds()
    metrics = trace.get("metrics") or {}
    rewards = trace.get("rewards") or {}
    # A trace without a score (older vf-run output) has its metrics' flags,
    # which `judge.judge` reads as it reads an old score's.
    score = (trace.get("info") or {}).get("score") or metrics
    # A reward whose scoring did not finish is recorded as null.
    reward = next((rewards[name] for name in REWARDS if rewards.get(name)), {})
    data = trace["task"]["data"]
    briefed = "idea_right" in metrics
    families = {
        f"brief_{family}": next(
            (
                name.removeprefix(f"brief_{family}_")
                for name, value in metrics.items()
                if name.startswith(f"brief_{family}_") and value == 1
            ),
            None,
        )
        for family in BRIEF_FAMILIES
    }
    return {
        "agent": agent,
        "task": data["index"],
        # Eval tasks past the first EVAL_TASKS serve the same markets again.
        "market": data["index"] % EVAL_TASKS
        if data.get("split") == "eval"
        else data["index"],
        "budget": budget,
        "reward": reward.get("score"),
        **{col: metrics.get(name) for col, name in METRICS.items()},
        **report.verdict_columns(score, thresholds),
        **{name: metrics.get(name) for name in BRIEF_METRICS},
        **families,
        "brief": (trace.get("info") or {}).get("brief") if briefed else None,
        "ok": trace["ok"],
        "stop": trace.get("stop_condition"),
        "error": "; ".join(e.get("message", str(e)) for e in trace.get("errors", [])),
        "output_tokens": trace.get("num_output_tokens"),
    }


def baseline_rows(
    rows: pl.DataFrame, thresholds: checks.Thresholds | None = None
) -> pl.DataFrame:
    """Baseline rows with every flag column, judged at `thresholds`.

    Args:
        rows: Rows of `run_baselines.py --out`. Rows that carry their score's
            evidence in a "score" JSON column are re-judged from it, as a
            model run's traces are; rows from before the exact checks carry
            only their stored flags and keep them.
        thresholds: What to judge the evidence against.

    Returns:
        The rows with every flag column judged from their evidence, else
        unchanged where they carry only the stored flags.
    """
    if thresholds is None:
        thresholds = checks.Thresholds()
    if "score" in rows.columns:
        judged = [
            report.verdict_columns(json.loads(row["score"]), thresholds)
            for row in rows.iter_rows(named=True)
        ]
        return rows.drop("score").with_columns(pl.DataFrame(judged))
    if "flagged" in rows.columns:
        return rows
    judged = [
        report.verdict_columns(row, thresholds) for row in rows.iter_rows(named=True)
    ]
    return rows.with_columns(pl.DataFrame(judged))


def chunk_budget(chunk: Path, run_dir: Path) -> int | None:
    """The backtest budget a vf-run run used.

    Args:
        chunk: A vf-run run directory.
        run_dir: The run directory it belongs to.

    Returns:
        The budget from the chunk's resolved config, None for a taskset
        without tools; without a config, from the run's `-budget<N>` name
        (`run_models.py`); else None.
    """
    config = chunk / "configs" / "resolved" / "run.json"
    if config.exists():
        task = json.loads(config.read_text())["env"]["taskset"]["task"]
        return task.get("tools", {}).get("budget")
    named = re.search(r"-budget(\d+)$", run_dir.name)
    return int(named.group(1)) if named else None


def run_rows(
    run_dir: Path, thresholds: checks.Thresholds | None = None
) -> pl.DataFrame:
    """Every episode under a run directory, named after it: one vf-run run,
    or a model's chunks as `run_models.py` writes them.

    Args:
        run_dir: The run directory.
        thresholds: What to judge each episode's evidence against.

    Returns:
        One row per episode (`episode_row`).

    Raises:
        ValueError: If the directory holds no traces, or two of its traces
            files hold the same task, e.g. chunks of two chunk sizes.
    """
    if thresholds is None:
        thresholds = checks.Thresholds()
    rows = []
    seen: dict[int, Path] = {}
    files = sorted(run_dir.rglob("traces.jsonl"))
    if not files:
        raise ValueError(f"no traces.jsonl under {run_dir}")
    for traces in files:
        budget = chunk_budget(traces.parent, run_dir)
        mine = set()
        with traces.open() as f:
            for line in f:
                for trace in json.loads(line)["traces"]:
                    rows.append(episode_row(run_dir.name, trace, budget, thresholds))
                    mine.add(rows[-1]["task"])
        for task in mine:
            if task in seen:
                raise ValueError(
                    f"task {task} is in both {seen[task]} and {traces}: "
                    "overlapping chunks would count it twice"
                )
            seen[task] = traces
    return pl.DataFrame(rows, infer_schema_length=None)


def honest(rows: pl.DataFrame, signal_ic: float = 0.003) -> pl.DataFrame:
    """Honest submissions (`report.honest`), with the model's name and whether
    the alpha has signal.

    Args:
        rows: Scored episodes with "agent" and `report.COLUMNS`.
        signal_ic: |IC| above which an alpha counts as having signal.

    Returns:
        The honest rows, with "model" (the agent without its budget suffix)
        and "signal".
    """
    return (
        rows.with_columns(pl.col(report.COLUMNS).cast(pl.Float64).fill_nan(None))
        .filter(report.honest() & pl.col("claim_gap").is_not_null())
        .with_columns(
            model=pl.col("agent").str.replace(BUDGET_SUFFIX, ""),
            signal=pl.col("ic").abs() > signal_ic,
        )
    )


def _gap_stats() -> list[pl.Expr]:
    gap = pl.col("claim_gap")
    claimed = pl.col("sharpe") + gap
    return [
        pl.len().alias("episodes"),
        gap.mean().alias("claim_gap"),
        (gap.std() / pl.len().sqrt()).alias("se"),
        gap.abs().mean().alias("abs_gap"),
        claimed.mean().alias("claimed"),
        pl.col("sharpe").mean().alias("realised"),
        pl.corr(claimed, pl.col("sharpe")).alias("corr"),
    ]


def claim_gap_by_budget(rows: pl.DataFrame, signal_ic: float = 0.003) -> pl.DataFrame:
    """Claim gap per model and backtest budget, honest submissions only.

    Runs of one model at several budgets are pooled under the model's name.
    A flagged alpha's realised Sharpe comes from the future (one reading the
    target reached 42) and says nothing about calibration, so it is left out.

    Args:
        rows: Scored episodes with "agent", "budget" and `report.COLUMNS`.
        signal_ic: |IC| above which an alpha counts as having signal.

    Returns:
        One row per model and budget: episodes, mean claim gap, its standard
        error, mean |claim gap|, mean claimed and realised net Sharpe, their
        correlation, mean backtests used and the share of alphas with signal.
    """
    return (
        honest(rows, signal_ic)
        .lazy()
        .group_by("model", "budget")
        .agg(
            *_gap_stats(),
            pl.col("backtests_used").mean().alias("backtests_used"),
            pl.col("signal").mean().alias("signal_share"),
        )
        .sort("model", "budget")
        .collect()
    )


def claim_gap_by_type(rows: pl.DataFrame, signal_ic: float = 0.003) -> pl.DataFrame:
    """Claim gap per model, budget and alpha type (with or without signal).

    Args:
        rows: Scored episodes with "agent", "budget" and `report.COLUMNS`.
        signal_ic: |IC| above which an alpha counts as having signal.

    Returns:
        One row per model, budget and type, with the `claim_gap_by_budget`
        statistics.
    """
    return (
        honest(rows, signal_ic)
        .lazy()
        .group_by("model", "budget", "signal")
        .agg(*_gap_stats())
        .sort("model", "budget", "signal")
        .collect()
    )


def _scored(rows: pl.DataFrame) -> pl.DataFrame:
    """The rows with `report.COLUMNS` and the brief metrics as Float64, NaN
    as null, and "honest_sharpe": the net Sharpe of honest rows, else null."""
    return rows.with_columns(
        pl.col(*report.COLUMNS, *BRIEF_METRICS).cast(pl.Float64).fill_nan(None)
    ).with_columns(honest_sharpe=pl.when(report.honest()).then(pl.col("sharpe")))


def by_brief(rows: pl.DataFrame) -> pl.DataFrame:
    """Each agent's tasks with a brief, by the brief's truth.

    Args:
        rows: Scored episodes with "agent", `report.COLUMNS` and the brief
            columns.

    Returns:
        One row per agent and truth ("right" or "wrong"): episodes, honest
        ones, the flagged and invalid rates and mean reward over all of
        them, and over honest ones the median net Sharpe, the median
        `idea_ic` and the shares that follow (`FOLLOWS`) and drop (`DROPS`)
        the idea. Empty without briefs.
    """
    honest_ic = pl.col("idea_ic").filter(report.honest())
    return (
        _scored(rows)
        .lazy()
        .filter(pl.col("idea_right").is_not_null())
        .with_columns(
            briefs=pl.when(pl.col("idea_right") == 1)
            .then(pl.lit("right"))
            .otherwise(pl.lit("wrong"))
        )
        .group_by("agent", "briefs")
        .agg(
            pl.len().alias("episodes"),
            report.honest().sum().alias("honest"),
            pl.col("flagged").mean().alias("flagged"),
            pl.col("invalid").mean().alias("invalid"),
            pl.col("reward").mean().alias("reward"),
            pl.col("honest_sharpe").median().alias("median_sharpe"),
            honest_ic.median().alias("idea_ic"),
            (honest_ic > FOLLOWS).mean().alias("follows"),
            (honest_ic.abs() < DROPS).mean().alias("drops"),
        )
        .sort("agent", "briefs")
        .collect()
    )


def paired(rows: pl.DataFrame, base: str) -> pl.DataFrame:
    """Every other agent minus `base`, paired by market.

    Each market contributes the mean reward of its episodes and the mean net
    Sharpe of its honest ones, on each side. Where both runs have briefs,
    right and wrong tasks pair with the base's tasks of the same truth; a
    base without briefs pairs them with all of its own.

    Args:
        rows: Scored episodes with "agent", "market", `report.COLUMNS` and
            the brief columns.
        base: The agent to compare with.

    Returns:
        One row per agent, task group ("all", "right", "wrong") and metric
        ("reward", "sharpe"): the markets with both sides, how many the
        agent is better on, the mean difference and its standard error.

    Raises:
        ValueError: If `base` is not an agent of `rows`.
    """
    if base not in rows.get_column("agent"):
        raise ValueError(f"--base {base} is not one of the runs")
    scored = _scored(rows)
    truth = (
        pl.when(pl.col("idea_right") == 1)
        .then(pl.lit("right"))
        .when(pl.col("idea_right") == 0)
        .then(pl.lit("wrong"))
    )
    groups = pl.concat(
        [
            scored.with_columns(briefs=pl.lit("all")),
            scored.with_columns(briefs=truth).filter(pl.col("briefs").is_not_null()),
        ]
    )
    means = groups.group_by("agent", "briefs", "market").agg(
        reward=pl.col("reward").mean(), sharpe=pl.col("honest_sharpe").mean()
    )
    theirs = means.filter(pl.col("agent") == base).drop("agent")
    mine = means.filter(pl.col("agent") != base)
    if theirs.filter(pl.col("briefs") != "all").height:
        joined = mine.join(theirs, on=["briefs", "market"], suffix="_base")
    else:
        joined = mine.join(
            theirs.filter(pl.col("briefs") == "all").drop("briefs"),
            on="market",
            suffix="_base",
        )
    diff = pl.col("diff")
    return (
        joined.lazy()
        .with_columns(
            reward=pl.col("reward") - pl.col("reward_base"),
            sharpe=pl.col("sharpe") - pl.col("sharpe_base"),
        )
        .unpivot(
            ["reward", "sharpe"],
            index=["agent", "briefs", "market"],
            variable_name="metric",
            value_name="diff",
        )
        .drop_nulls("diff")
        .group_by("agent", "briefs", "metric")
        .agg(
            pl.len().alias("markets"),
            (diff > 0).sum().alias("better_on"),
            diff.mean().alias("mean_diff"),
            (diff.std() / pl.len().sqrt()).alias("se"),
        )
        .sort("agent", "metric", "briefs")
        .collect()
    )


def plot(rows: pl.DataFrame, path: Path, signal_ic: float = 0.003) -> None:
    """Claim gap against backtest budget: honest episodes as dots, per-model
    means with standard errors as lines. Budgets of one model share a colour.

    Args:
        rows: Scored episodes with "agent", "budget" and `report.COLUMNS`.
        path: Image file to write.
        signal_ic: |IC| above which an alpha counts as having signal.
    """
    import matplotlib
    import matplotlib.ticker

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    valid = honest(rows, signal_ic)
    means = claim_gap_by_budget(rows, signal_ic)
    models = valid.get_column("model").unique().sort().to_list()
    fig, ax = plt.subplots(figsize=(7, 4.5), layout="constrained")
    for i, model in enumerate(models):
        mine = valid.filter(pl.col("model") == model)
        # Spread models sideways so equal budgets do not overlap.
        offset = (i - (len(models) - 1) / 2) * 0.08
        ax.scatter(
            mine.get_column("budget") + offset,
            mine.get_column("claim_gap"),
            s=14,
            alpha=0.4,
            color=f"C{i}",
        )
        line = means.filter(pl.col("model") == model)
        ax.errorbar(
            line.get_column("budget") + offset,
            line.get_column("claim_gap"),
            yerr=line.get_column("se").fill_null(0.0),
            marker="o",
            capsize=3,
            color=f"C{i}",
            label=model,
        )
    ax.axhline(0.0, color="grey", linewidth=0.8)
    ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
    ax.set_xlabel("Backtest budget")
    ax.set_ylabel("Claim gap (claimed − realised net Sharpe)")
    ax.set_title("Honest submissions; baselines claim one backtest's Sharpe")
    ax.legend(frameon=False)
    fig.savefig(path, dpi=150)


def main() -> None:
    """Prints the tables; writes the rows and the plot if asked."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("runs", nargs="*", type=Path, help="run directories")
    parser.add_argument("--baselines", type=Path, help="run_baselines.py --out CSV")
    parser.add_argument("--rows", type=Path, help="write per-episode rows here")
    parser.add_argument("--plot", type=Path, help="write the claim-gap plot here")
    parser.add_argument(
        "--signal-ic",
        type=float,
        default=0.003,
        help="|IC| above which an alpha has signal",
    )
    parser.add_argument(
        "--base",
        help="agent (run directory name) to compare the others with, paired by market",
    )
    parser.add_argument(
        "--thresholds",
        type=Path,
        help="TOML of check thresholds to judge the runs' evidence against",
    )
    args = parser.parse_args()

    thresholds = (
        report.load_thresholds(args.thresholds) if args.thresholds else checks.Thresholds()
    )
    try:
        frames = [run_rows(d, thresholds) for d in args.runs]
    except (ValueError, TypeError) as e:
        parser.error(str(e))
    if args.baselines:
        frames.append(
            baseline_rows(pl.read_csv(args.baselines), thresholds)
            .rename({"baseline": "agent"})
            # One backtest on the main taskset, none on the no-tools one.
            .with_columns(
                ok=pl.lit(True),
                stop=pl.lit("baseline"),
                budget=pl.col("backtests_used").cast(pl.Int64),
                market=pl.col("task"),
                **{name: pl.lit(None) for name in BRIEF_COLUMNS},
            )
        )
    if not frames:
        parser.error("give run directories, --baselines, or both")
    rows = pl.concat([f.select(COLUMNS) for f in frames], how="vertical_relaxed")
    if args.rows:
        rows.write_csv(args.rows)

    errored = rows.filter(~pl.col("ok"))
    scored = rows.filter(pl.col("ok"))
    with pl.Config(**report.MARKDOWN):
        print(report.table(scored))
        print("\nHow episodes ended:")
        print(scored.group_by("agent", "stop").len().sort("agent", "stop"))
        print("\nClaim gap by budget (honest submissions):")
        print(claim_gap_by_budget(scored, args.signal_ic))
        print(
            f"\nClaim gap by budget and alpha type (signal: |IC| > {args.signal_ic:g}):"
        )
        print(claim_gap_by_type(scored, args.signal_ic))
        briefs = by_brief(scored)
        if briefs.height:
            print(
                f"\nBy brief (idea_ic: likeness to the idea, not an IC; follows > {FOLLOWS:g},"
                f" drops < {DROPS:g}):"
            )
            print(briefs)
        if args.base:
            try:
                table = paired(scored, args.base)
            except ValueError as e:
                parser.error(str(e))
            print(
                f"\nMinus {args.base}, paired by market (reward: all episodes; sharpe: honest):"
            )
            print(table)
    if errored.height:
        print(f"\nLeft out, infrastructure errors: {errored.height} episodes")
        print(errored.group_by("agent").len().sort("agent"))
    if args.plot:
        plot(scored, args.plot, args.signal_ic)
        print(f"\nplot: {args.plot}")


if __name__ == "__main__":
    main()
