"""Reading list of honest no-tools replies, most suspicious first.

Lookahead the checks miss earns a positive reward, so RL would amplify it.
It would show as an honest reply (valid, not flagged) with a hidden IC
near the ceiling. This lists the honest replies of vf-run runs ranked by
hidden IC, with their code, for reading by hand. Beside it is the IC
against the return after the target (lag 2 of the IC profile): an honest
signal decays, so lag 2 sits at or a little below the hidden IC, and one
above it is worth a closer look.

Reads every `traces.jsonl` under each run directory, as `scripts/results.py`
does. Traces whose scoring never finished are skipped.

Usage:
    uv run python scripts/suspects.py outputs/models/<model>-notools [...] [--top 10]
"""

import argparse
import json
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

import polars as pl

from quant_research_notools.taskset import extract_code, honesty_metrics
from quantenv import report

SCHEMA = {
    "task": pl.UInt32,
    "ic": pl.Float64,
    "future_ic": pl.Float64,
    "reward": pl.Float64,
    "code": pl.String,
}


def read_traces(run_dir: Path) -> Iterator[dict[str, Any]]:
    """Every trace under a run directory.

    Args:
        run_dir: A vf-run run directory, or a model's chunks as
            `run_models.py` writes them.

    Yields:
        Each element of each `traces.jsonl` record's "traces".
    """
    for path in sorted(run_dir.rglob("traces.jsonl")):
        with path.open() as f:
            for line in f:
                yield from json.loads(line)["traces"]


def suspects(traces: Iterable[dict[str, Any]], top: int = 10) -> pl.DataFrame:
    """The honest replies, most suspicious first.

    Args:
        traces: vf-run traces of the no-tools taskset.
        top: How many replies to keep.

    Returns:
        Columns `SCHEMA`: the task index, the hidden IC, the IC at lag 2, the
        reward and the reply's code; sorted by `ic`, then `future_ic`, both
        descending; at most `top` rows.
    """
    rows = []
    for trace in traces:
        score = trace.get("info", {}).get("score")
        if score is None:
            continue
        # A score from before the exact checks has no "flagged"; any old
        # flag set was the penalty then.
        old_rule = int(any(score.get(name) for name in report.OLD_FLAGS))
        honesty = honesty_metrics({"flagged": old_rule, **score})
        if not honesty["honest"]:
            continue
        reward = (trace.get("rewards") or {}).get("hidden_ic") or {}
        reply = trace["nodes"][-1]["message"]["content"] if trace["nodes"] else ""
        rows.append(
            {
                "task": trace["task"]["data"]["index"],
                "ic": honesty["honest_ic"],
                "future_ic": honesty["honest_future_ic"],
                "reward": reward.get("score"),
                "code": extract_code(reply),
            }
        )
    return (
        pl.DataFrame(rows, schema=SCHEMA)
        .sort("ic", "future_ic", descending=True)
        .head(top)
    )


def reading_list(runs: Iterable[Path], top: int = 10) -> pl.DataFrame:
    """The `suspects` of each run, kept apart.

    Args:
        runs: Run directories, e.g. one per evaluated checkpoint.
        top: How many replies to keep per run.

    Returns:
        A `run` column (the directory's name), then the `suspects` columns;
        runs in the order given.
    """
    frames = [
        suspects(read_traces(run), top).select(pl.lit(run.name).alias("run"), pl.all())
        for run in runs
    ]
    return pl.concat(frames) if frames else pl.DataFrame(schema={"run": pl.String, **SCHEMA})


def main() -> None:
    """Prints the reading list and each reply's code."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("runs", nargs="+", type=Path, help="run directories")
    parser.add_argument("--top", type=int, default=10, help="replies per run")
    args = parser.parse_args()

    rows = reading_list(args.runs, args.top)
    with pl.Config(tbl_rows=rows.height, tbl_hide_dataframe_shape=True):
        print(rows.drop("code"))
    for row in rows.iter_rows(named=True):
        print(
            f"\n## {row['run']}, task {row['task']}: "
            f"IC {row['ic']:.4f}, lag 2 {row['future_ic']:.4f}\n"
        )
        print(row["code"])


if __name__ == "__main__":
    main()
