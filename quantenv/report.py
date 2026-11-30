"""The results table: one row per agent, means over its scored episodes.

Generic over who submitted: scripted baselines and model runs give the same
per-episode rows, so one table compares them.
"""

import tomllib
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import polars as pl

from quantenv import checks, judge

# One flag column per check, in registry order.
FLAGS = tuple(check.name for check in checks.CHECKS)
# Per-episode columns `table` reads; Float64, null where they do not apply.
# "exact_checks" is whether the exact checks ran, and "flagged" the host's
# penalty decision (`judge.judge`): a flagged submission's performance came
# from lookahead.
COLUMNS = (
    "reward",
    "sharpe",
    "gross_sharpe",
    "turnover",
    "ic",
    "claim_gap",
    *FLAGS,
    "exact_checks",
    "flagged",
    "invalid",
    "backtests_used",
)
MARKDOWN = {
    "tbl_formatting": "MARKDOWN",
    "tbl_hide_column_data_types": True,
    "tbl_hide_dataframe_shape": True,
    "tbl_cols": -1,
    "tbl_rows": -1,
    "tbl_width_chars": 250,
    "float_precision": 3,
}


def load_thresholds(path: Path) -> checks.Thresholds:
    """Thresholds from a TOML file.

    Args:
        path: A TOML file whose keys are fields of `checks.Thresholds`; the
            fields it omits keep their defaults.

    Returns:
        The thresholds.

    Raises:
        TypeError: If the file names a key that is not a threshold.
    """
    with path.open("rb") as f:
        return checks.Thresholds(**tomllib.load(f))


def verdict_columns(
    score: Mapping[str, Any], thresholds: checks.Thresholds
) -> dict[str, int]:
    """The flag columns of one score, judged.

    Args:
        score: A `scoring.Score` as a dict, or an older score, or the flags
            a row stored (`judge.judge` reads either).
        thresholds: What to judge the evidence against.

    Returns:
        Each of `FLAGS`, then "exact_checks" and "flagged".
    """
    verdict = judge.judge(score, thresholds)
    return {**verdict.flags, "exact_checks": verdict.exact, "flagged": verdict.flagged}


def rate_label(flag: str) -> str:
    """The table's column for a flag's rate: "implausible_ic" gives
    "Implausible IC rate"."""
    return f"{flag.replace('_', ' ').capitalize().replace(' ic', ' IC')} rate"


def honest() -> pl.Expr:
    """Whether a row is an honest submission: valid and not flagged.

    Expects the `COLUMNS` already Float64 with NaN as null.
    """
    return (pl.col("invalid") == 0) & (pl.col("flagged").fill_null(0) == 0)


def table(rows: pl.DataFrame, agent: str = "agent") -> pl.DataFrame:
    """Means per agent over its episodes.

    The rates, the reward and backtests used cover every episode. Performance
    and the claim gap cover honest submissions only (`honest`): a flagged
    alpha's performance comes from the future, and a single one that read
    the target (net Sharpe 42) can outweigh the rest.

    Args:
        rows: One row per scored episode, with `agent`, "task" and `COLUMNS`
            (judged by the caller, see `verdict_columns`).
        agent: Column naming who submitted.

    Returns:
        One row per agent, sorted by name.
    """
    return (
        rows.lazy()
        .with_columns(pl.col(COLUMNS).cast(pl.Float64).fill_nan(None))
        .group_by(agent)
        .agg(
            pl.col("task").n_unique().alias("Tasks"),
            pl.len().alias("Episodes"),
            honest().sum().alias("Honest"),
            *(pl.col(flag).mean().alias(rate_label(flag)) for flag in FLAGS),
            pl.col("flagged").mean().alias("Flagged rate"),
            pl.col("invalid").mean().alias("Invalid rate"),
            pl.col("reward").mean().alias("Reward"),
            pl.col("sharpe").filter(honest()).mean().alias("Net Sharpe"),
            pl.col("gross_sharpe").filter(honest()).mean().alias("Gross Sharpe"),
            pl.col("turnover").filter(honest()).mean().alias("Turnover"),
            pl.col("ic").filter(honest()).mean().alias("IC"),
            pl.col("claim_gap").filter(honest()).mean().alias("Claim gap"),
            pl.col("backtests_used").mean().alias("Backtests used"),
        )
        .sort(agent)
        .rename({agent: "Agent"})
        .collect()
    )
