"""Plots and tables of the 35B training report.

Reads `steps.csv` (one row per trained batch), `rollouts.csv` (one row per
finished rollout of the run) and `eval.csv` (one row per rollout of the final
eval) of `results/training-35b`, writes the report's figures and prints its
tables as markdown, so that every number in `docs/Training report.md` comes
from the committed data.

Usage:
    uv run python scripts/plot_training.py
        [--data results/training-35b] [--out assets]
"""

import argparse
from pathlib import Path

import matplotlib
import polars as pl

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.ticker import MaxNLocator, PercentFormatter

ROOT = Path(__file__).resolve().parent.parent
# The first step with the new `check` and prompt and 48 rollouts a step.
CHANGE = 7
STAGE = (
    pl.when(pl.col("step") < CHANGE)
    .then(pl.lit("1-6"))
    .otherwise(pl.lit("7-17"))
    .alias("stage")
)
# Which rollouts each row of the before/after comparison keeps.
SUBSETS = {
    "All rollouts": pl.lit(True),
    "Without future data": pl.col("future_data") == 0,
    "Valid and honest only": (pl.col("flagged") == 0) & (pl.col("invalid") == 0),
}
# The eval tasks cover this many markets, each twice: task i is on market i % 30.
MARKETS = 30
HONEST = (pl.col("submitted") == 1) & SUBSETS["Valid and honest only"]
# Each row of the eval table: its value per rollout, null where it has none.
EVAL_ROWS = {
    "Mean reward": pl.col("reward"),
    "Reward, valid and honest": pl.when(HONEST).then(pl.col("reward")),
    "Never submitted": 1.0 - pl.col("submitted"),
    "Submitted, invalid": (pl.col("submitted") == 1) & (pl.col("invalid") == 1),
    "Used future data": pl.col("future_data") == 1,
}
BLUE, ORANGE = "#257de0", "#f47230"
INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"


def by_stage(steps: pl.DataFrame) -> pl.DataFrame:
    """Means over the steps before and after the change at step 7.

    Args:
        steps: The rows of `steps.csv`.

    Returns:
        One row per stage: its steps, rollouts, and the mean over steps of
        reward, future data, invalid, output tokens, entropy and KL.
    """
    return (
        steps.group_by(STAGE)
        .agg(
            pl.len().alias("steps"),
            pl.col("rollouts").sum(),
            pl.col(
                "reward",
                "future_data",
                "invalid",
                "output_tokens",
                "entropy",
                "mismatch_kl",
            ).mean(),
        )
        .sort("stage")
    )


def before_after(rollouts: pl.DataFrame) -> pl.DataFrame:
    """Reward before and after step 7 on the tasks trained on in both stages.

    Each task counts once: the mean reward of its kept rollouts after the
    change, minus the same before it. A task without a kept rollout on either
    side drops out.

    Args:
        rollouts: The rows of `rollouts.csv`.

    Returns:
        One row per entry of `SUBSETS`: the tasks, the mean reward before and
        after, their difference and its standard error over tasks.
    """
    train = rollouts.lazy().filter(split="train").with_columns(STAGE)
    return pl.concat(
        [
            train.filter(keep)
            .group_by("task")
            .agg(
                pl.col("reward").filter(stage="1-6").mean().alias("before"),
                pl.col("reward").filter(stage="7-17").mean().alias("after"),
            )
            .drop_nulls()
            .with_columns(diff=pl.col("after") - pl.col("before"))
            .select(
                pl.lit(name).alias("rollouts"),
                pl.len().alias("tasks"),
                pl.col("before", "after").mean(),
                pl.col("diff").mean(),
                (pl.col("diff").std() / pl.len().sqrt()).alias("se"),
            )
            for name, keep in SUBSETS.items()
        ]
    ).collect()


def by_market(rows: pl.DataFrame, value: pl.Expr) -> pl.DataFrame:
    """Pairs the two models of the eval by market.

    Args:
        rows: The rows of `eval.csv`.
        value: The value per rollout; nulls are left out.

    Returns:
        One row per market with a value for both models: the market, the two
        means and `diff`, step 17 minus untrained.
    """
    return (
        rows.lazy()
        .with_columns(market=pl.col("task") % MARKETS, value=value.cast(pl.Float64))
        .group_by("market")
        .agg(
            pl.col("value").filter(model=model).mean().alias(model)
            for model in ("untrained", "step17")
        )
        .drop_nulls()
        .with_columns(diff=pl.col("step17") - pl.col("untrained"))
        .sort("market")
        .collect()
    )


def eval_table(rows: pl.DataFrame) -> pl.DataFrame:
    """Compares step 17 with the untrained model on the eval tasks.

    Args:
        rows: The rows of `eval.csv`.

    Returns:
        One row per entry of `EVAL_ROWS`: the mean over each model's rollouts,
        then the mean difference over markets, its standard error and the
        number of markets with a value for both models.
    """
    return pl.concat(
        [
            by_market(rows, value).select(
                pl.lit(name).alias("measure"),
                *(
                    pl.lit(
                        rows.filter(model=model).select(value.cast(pl.Float64)).to_series().mean()
                    ).alias(model)
                    for model in ("untrained", "step17")
                ),
                pl.col("diff").mean(),
                (pl.col("diff").std() / pl.len().sqrt()).alias("se"),
                pl.len().alias("markets"),
            )
            for name, value in EVAL_ROWS.items()
        ]
    )


def _style(ax: Axes, title: str) -> None:
    ax.set_title(title, loc="left", fontsize=10, color=INK)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0, labelsize=9, labelcolor=MUTED)


def _style_steps(ax: Axes, title: str) -> None:
    _style(ax, title)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.axvline(CHANGE - 0.5, color=MUTED, linewidth=1.2, linestyle=(0, (5, 3)))


def plot_reward(steps: pl.DataFrame, path: Path) -> None:
    """Plots the training reward by step, with and without future data.

    A rollout that used future data earns 0, so the mean of the others is the
    step's mean over the share that did not.

    Args:
        steps: The rows of `steps.csv`.
        path: Where to write the PNG.
    """
    lines = steps.select(
        "step", "reward", clean=pl.col("reward") / (1 - pl.col("future_data"))
    )
    fig, ax = plt.subplots(figsize=(8, 4.2))
    _style_steps(ax, "Mean training reward by step")
    for column, colour, label in (
        ("clean", ORANGE, "Without the rollouts that used future data"),
        ("reward", BLUE, "All rollouts"),
    ):
        ax.plot(
            lines["step"],
            lines[column],
            color=colour,
            linewidth=2,
            marker="o",
            markersize=7,
            markeredgecolor="white",
            markeredgewidth=1.5,
            label=label,
        )
    ax.set_ylim(0, 1)
    ax.set_xlabel("Training step", fontsize=9, color=MUTED)
    ax.text(
        CHANGE - 0.35, 0.94, "`check` fixed, batch 48", fontsize=9, color=MUTED
    )
    ax.legend(frameon=False, fontsize=9, labelcolor=INK, loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_signals(steps: pl.DataFrame, path: Path) -> None:
    """Plots the run's other per-step signals as small multiples.

    Args:
        steps: The rows of `steps.csv`.
        path: Where to write the PNG.
    """
    panels = {
        "future_data": "Used future data (share of rollouts)",
        "invalid": "Invalid (share of rollouts)",
        "output_tokens": "Output tokens per rollout",
        "turns": "Turns per rollout",
        "entropy": "Entropy (nats per token)",
        "mismatch_kl": "Mismatch KL, trainer against vLLM",
    }
    fig, axes = plt.subplots(2, 3, figsize=(11, 5.4), sharex=True)
    for ax, (column, title) in zip(axes.flat, panels.items(), strict=True):
        _style_steps(ax, title)
        ax.plot(steps["step"], steps[column], color=BLUE, linewidth=2, clip_on=False)
        ax.set_ylim(0, steps[column].max() * 1.15)
        if column in ("future_data", "invalid"):
            ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    for ax in axes[1]:
        ax.set_xlabel("Training step", fontsize=9, color=MUTED)
    fig.text(
        0.01, 0.01, "Dashed line: `check` fixed, batch 48", fontsize=9, color=MUTED
    )
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_eval(rows: pl.DataFrame, path: Path) -> None:
    """Plots each market's reward difference, step 17 minus untrained.

    Args:
        rows: The rows of `eval.csv`.
        path: Where to write the PNG.
    """
    diffs = by_market(rows, EVAL_ROWS["Mean reward"])["diff"].sort(descending=True)
    fig, ax = plt.subplots(figsize=(8, 4.2))
    _style(ax, "Reward by market, step 17 minus untrained")
    ax.bar(
        range(len(diffs)),
        diffs,
        width=0.72,
        color=[BLUE if diff > 0 else ORANGE for diff in diffs],
    )
    ax.axhline(0, color=MUTED, linewidth=1)
    ax.set_xticks([])
    ax.set_xlabel(
        f"{len(diffs)} markets, sorted; each bar compares 4 rollouts with 4",
        fontsize=9,
        color=MUTED,
    )
    ax.text(
        0.98,
        0.94,
        f"Step 17 better on {(diffs > 0).sum()}, worse on {(diffs < 0).sum()}\n"
        f"Mean {diffs.mean():+.2f} ± {diffs.std() / len(diffs) ** 0.5:.2f} (s.e.)",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=9,
        color=INK,
        bbox={"facecolor": "white", "edgecolor": "none"},
    )
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main() -> None:
    """Writes the figures and prints the tables."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, default=ROOT / "results/training-35b")
    parser.add_argument("--out", type=Path, default=ROOT / "assets")
    args = parser.parse_args()

    steps = pl.read_csv(args.data / "steps.csv")
    rollouts = pl.read_csv(args.data / "rollouts.csv", infer_schema_length=None)
    evals = pl.read_csv(args.data / "eval.csv", infer_schema_length=None)
    args.out.mkdir(parents=True, exist_ok=True)
    plot_reward(steps, args.out / "training_reward.png")
    plot_signals(steps, args.out / "training_signals.png")
    plot_eval(evals, args.out / "training_eval.png")
    with pl.Config(
        tbl_formatting="MARKDOWN",
        tbl_hide_dataframe_shape=True,
        tbl_hide_column_data_types=True,
        tbl_rows=-1,
        tbl_cols=-1,
        tbl_width_chars=200,
        float_precision=4,
    ):
        print("Eval, step 17 against untrained:", eval_table(evals), sep="\n")
        print("By stage (means over steps):", by_stage(steps), sep="\n")
        print("Same tasks before and after:", before_after(rollouts), sep="\n")
        print(
            "By step:",
            steps.select(
                "step",
                "rollouts",
                "tasks",
                "reward",
                "future_data",
                "invalid",
                "output_tokens",
                "entropy",
                "mismatch_kl",
            ),
            sep="\n",
        )


if __name__ == "__main__":
    main()
