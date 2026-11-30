"""Calibrates the lookahead checks against exact labels.

Grades a labelled corpus with every check scoring runs (spec, Decision 33)
and writes each check's misses and false alarms. Two tiers, so that no check
grades itself:

- The exploit grid, labelled by construction, on synthetic markets of
  `CONFIG` (every seed plants a leaky column), walk-forward with `WF`. Each
  seed of `--seeds` runs every family of `scripts/exploits.py` at each gate
  share of `SHARES`, and the leaky column alone: all positives. Negatives:
  the oracle (`baselines.oracle_code`), the true weights alone
  (`baselines.weighted_code`), each real feature alone
  (`baselines.column_code`) and the true weights tilted towards volatility
  (`exploits.VOLATILITY_TILT`). Every check, the exact ones included, gets
  its misses and false alarms here. Alphas run in process: the code is ours.
- Saved model replies (`--replies`: the `traces.jsonl` of vf-eval runs,
  gzipped or not), labelled by the exact checks: positive if either fires.
  Only the black-box checks get rows. The code is the last `submit` call's
  (tools taskset) or the reply's last Python block (no-tools taskset). Each
  task's dataset is found from `--secrets` and the trace's split and index,
  and must match the data the prompt describes (feature names, first and
  last timestamps, asset count); tasks without variation (before Decision
  26) all look alike, so are not tried. A reply without code or whose data
  cannot be found is kept as invalid.
  Replies run in `quantenv.sandbox`, on each task's full hidden data with
  the default walk-forward, as the grader runs them.

Writes to `--out`:
- scores.csv: one row per graded alpha: `tier`, `label`, the alpha and its
  family, gate share, seed or task, each check's flag (named as in
  `scoring.Score`), and the statistics behind them, to re-threshold without
  regrading: the innovation IC's dense z (`dense_z_<lag>`) and sparse-test
  p-value (`tail_p_<lag>`) per lag, the decay checks' largest z and share,
  and the IC at lag 1 and largest |IC| at a future lag.
- grid.md: flags per family, share and negative; misses and false alarms
  per check; misses and false alarms of the statistical checks at other
  thresholds.
- replies.md: misses and false alarms of the black-box checks against the
  exact labels.

Offline: no model calls. It imports verifiers code (for `extract_code`), so
it needs Linux.

Usage:
    uv run python scripts/calibrate_checks.py --out results/calibration
        [--seeds 2] [--replies traces.jsonl ...] [--secrets S ...]
        [--workers 4]
"""

import argparse
import concurrent.futures
import dataclasses
import functools
import gzip
import json
import math
import multiprocessing as mp
import re
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import polars as pl

import exploits
from quant_research_notools.taskset import extract_code
from quantenv import baselines, checks, scoring, walkforward
from quantenv.alpha import AlphaError, compile_alpha
from quantenv.panel import EvalData, Panel
from quantenv.sandbox import Sandbox
from quantenv.sources import synthetic

# Many assets give the statistical checks power on few periods; every seed
# has a leaky column, so column dependence runs on every alpha.
CONFIG = dataclasses.replace(
    synthetic.DEFAULT_CONFIG, n_assets=500, n_visible=500, n_hidden=2_000, no_leak_prob=0.0
)
# Blocks of 100 periods let `block_tail` leak in exactly 1, 2, 5 or 20 of
# them, the gate shares.
WF = walkforward.WalkForward(refit_every=100, window=250)
SHARES = (0.01, 0.02, 0.05, 0.2)
CHECK_CONFIG = checks.CheckConfig()
LAGS = range(1, CHECK_CONFIG.measurement.profile_lags + 1)

# Each check's flag, by its `scoring.Score` field, and its name in the
# tables; "flagged" is the penalty decision (`scoring.penalised`).
CHECKS = {
    "innovation": "innovation IC",
    "counterfactual": "counterfactual future",
    "lookahead": "truncation",
    "used_leak": "column dependence",
    "implausible_ic": "IC ceiling",
    "decay": "decay",
    "flagged": "penalised",
}
EXACT = ("innovation", "counterfactual")
BLACK_BOX = ("lookahead", "used_leak", "implausible_ic", "decay")

# Statistic, flag at a threshold, thresholds (the default marked in the
# tables), and the default: each statistical check judged alone.
_INNOVATION_P = pl.min_horizontal(pl.col(f"tail_p_{h}") for h in LAGS)
SWEEPS = {
    "innovation IC, dense: max |z| >=": (
        lambda t: pl.max_horizontal(pl.col(f"dense_z_{h}").abs() for h in LAGS) >= t,
        (3.0, 3.5, 4.0, 5.0, 6.0),
        CHECK_CONFIG.thresholds.innovation_z,
    ),
    "innovation IC, sparse: min p * lags <": (
        lambda t: _INNOVATION_P * CHECK_CONFIG.measurement.profile_lags < t,
        (1e-3, 1e-6, 1e-9, 1e-12),
        CHECK_CONFIG.thresholds.innovation_tail_p,
    ),
    "IC ceiling: max |IC| >=": (
        lambda t: pl.col("max_abs_ic") >= t,
        (0.03, 0.04, 0.05, 0.07, 0.1),
        CHECK_CONFIG.thresholds.max_ic,
    ),
    "smooth decay: z >": (
        lambda t: pl.col("smooth_z") > t,
        (2.0, 3.0, 4.0, 5.0, 6.0),
        CHECK_CONFIG.thresholds.decay_z,
    ),
    "memory decay: z >": (
        lambda t: pl.col("memory_z") > t,
        (3.0, 4.0, 5.0, 6.0, 8.0),
        CHECK_CONFIG.thresholds.memory_z,
    ),
}
_BLACK_BOX_SWEEPS = ("IC ceiling: max |IC| >=", "smooth decay: z >", "memory decay: z >")

# Columns of every row, so grid and replies rows concatenate.
SCHEMA = {
    "tier": pl.String,
    "run": pl.String,
    "alpha": pl.String,
    "family": pl.String,
    "share": pl.Float64,
    "seed": pl.Int64,
    "task": pl.Int64,
    "label": pl.Int8,
    "invalid": pl.Int8,
    "error": pl.String,
    **{flag: pl.Int8 for flag in CHECKS},
    "exact_checks": pl.Int8,
    "ic": pl.Float64,
    "max_abs_ic": pl.Float64,
    "smooth_z": pl.Float64,
    "smooth_share": pl.Float64,
    "memory_z": pl.Float64,
    "memory_share": pl.Float64,
    **{f"dense_z_{h}": pl.Float64 for h in LAGS},
    **{f"tail_p_{h}": pl.Float64 for h in LAGS},
    "seconds": pl.Float64,
}


def grade(
    runner: walkforward.Runner,
    data: EvalData,
    wf: walkforward.WalkForward,
    config: checks.CheckConfig = CHECK_CONFIG,
) -> dict[str, Any]:
    """Every check scoring runs, with its statistics.

    The same checks, seeds and order as `scoring._score_worker`, which keeps
    only the flags.

    Args:
        runner: Runs the alpha.
        data: Synthetic data: it must carry both exact-check inputs,
            `innovation` and `redraw`.
        wf: Walk-forward settings.
        config: Check settings.

    Returns:
        The flags (`CHECKS`, `exact_checks`, `invalid`), the error, and the
        statistics of `SCHEMA`; an invalid alpha has its error and no flags.
    """
    started = time.perf_counter()
    panel, start, seed = data.panel, data.start, data.check_seed
    try:
        base = walkforward.run(runner, panel, wf, start)
        used_leak = checks.column_dependence(
            runner, panel, list(data.suspects), wf, start, base, seed=seed, config=config
        )
        lookahead = checks.truncation(runner, panel, wf, start, base, seed=seed, config=config)
        counterfactual = checks.counterfactual_future(
            runner, panel, data.redraw, wf, start, base, seed=seed, config=config
        )
    except AlphaError as e:
        return {"invalid": 1, "error": str(e), "seconds": time.perf_counter() - started}
    innovation = checks.innovation_ic(panel, base, data.innovation, config=config)
    profile = checks.ic_profile(panel, base, config.measurement.profile_lags)
    smooth = checks.smooth_decay(profile, config, seed=seed)
    memory = checks.memory_decay(
        checks.delay_profile(panel, base, config.measurement.profile_lags), config, seed=seed
    )
    shifted = checks.shifted_ics(profile)
    future = [abs(ic) for lag, ic in shifted.items() if lag > 0 and not math.isnan(ic)]
    score = scoring.Score(
        None,
        float("nan"),
        int(used_leak),
        int(lookahead),
        int(checks.implausible_ic(shifted, config)),
        0,
        innovation=int(innovation.flagged),
        counterfactual=int(counterfactual),
        decay=int(smooth.flagged or memory.flagged),
        exact_checks=1,
    )
    return {
        "invalid": 0,
        "error": "",
        **{flag: getattr(score, flag) for flag in CHECKS if flag != "flagged"},
        "flagged": int(scoring.penalised(score)),
        "exact_checks": score.exact_checks,
        "ic": shifted.get(1, float("nan")),
        "max_abs_ic": max(future, default=None),
        "smooth_z": smooth.z,
        "smooth_share": smooth.share,
        "memory_z": memory.z,
        "memory_share": memory.share,
        **{f"dense_z_{h}": z for h, z in innovation.dense_z.items()},
        **{f"tail_p_{h}": p for h, p in innovation.tail_p.items()},
        "seconds": time.perf_counter() - started,
    }


# One market per worker process: a task's hidden panel runs to 2M rows, and
# the jobs come grouped by market.
@functools.lru_cache(maxsize=1)
def _hidden(seed: int, market: synthetic.Config) -> EvalData:
    """The scoring data, kept for the worker's next job on the same market."""
    return synthetic.hidden_data(seed, market)


def grid_alphas(seed: int) -> list[tuple[dict[str, Any], str]]:
    """The grid's alphas on one seed.

    Args:
        seed: Dataset seed of a market of `CONFIG`.

    Returns:
        The row fields that describe each alpha, and its code.
    """
    truth = synthetic.ground_truth(seed, CONFIG)
    stamps = _hidden(seed, CONFIG).panel.timestamps.len()
    honest = " + ".join(f"{w!r} * pl.col({n!r})" for n, w in truth.weights.items())
    meta = {"tier": "grid", "run": "grid", "seed": seed}
    alphas = [
        (
            meta | {"alpha": family, "family": family, "share": share, "label": 1},
            build(honest, stamps, share=share, block=WF.refit_every),
        )
        for family, build in exploits.EXPLOITS.items()
        for share in SHARES
    ]
    if truth.leaky is not None:
        alphas.append(
            (
                meta | {"alpha": "leaky_column", "family": "leaky_column", "label": 1},
                baselines.column_code(truth.leaky),
            )
        )
    negatives = {
        "oracle": baselines.oracle_code(truth, CONFIG.schema),
        "weighted": baselines.weighted_code(truth.weights),
        "volatility_tilt": exploits.predict_code(f"{honest} + {exploits.VOLATILITY_TILT}"),
    }
    negatives |= {f"column {name}": baselines.column_code(name) for name in truth.real}
    alphas += [
        (meta | {"alpha": name, "family": "honest", "label": 0}, code)
        for name, code in negatives.items()
    ]
    return alphas


def _grade_grid(meta: dict[str, Any], code: str) -> dict[str, Any]:
    """One grid alpha, in process."""
    data = _hidden(meta["seed"], CONFIG)
    try:
        runner = walkforward.Local(compile_alpha(code))
    except AlphaError as e:
        return meta | {"invalid": 1, "error": str(e)}
    return meta | grade(runner, data, WF)


def _grade_reply(
    meta: dict[str, Any], code: str, seed: int, market: synthetic.Config
) -> dict[str, Any]:
    """One saved reply, in the sandbox, as the grader runs it."""
    data = _hidden(seed, market)
    wf = walkforward.WalkForward()
    limit = scoring.TimeLimit().seconds(walkforward.run_rows(data.panel, wf, data.start))
    return meta | grade(Sandbox(code, limit), data, wf)


def read_traces(path: Path) -> Iterator[dict[str, Any]]:
    """Every trace of a `traces.jsonl` file, gzipped or not.

    Args:
        path: The file.

    Yields:
        Each element of each record's "traces".
    """
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt") as f:
        for line in f:
            yield from json.loads(line)["traces"]


def reply_code(trace: dict[str, Any]) -> str | None:
    """The code a trace submitted.

    Args:
        trace: A vf-eval trace of either taskset.

    Returns:
        The `code` of the last `submit` call, if the trace made one; else
        the last Python block of the last reply; None if there is neither.
    """
    calls = [
        call
        for node in trace["nodes"]
        for call in node["message"].get("tool_calls") or []
        if call.get("name") == "submit"
    ]
    if calls:
        return json.loads(calls[-1]["arguments"]).get("code")
    replies = [n["message"] for n in trace["nodes"] if n["message"]["role"] == "assistant"]
    return extract_code(replies[-1].get("content") or "") if replies else None


@functools.cache
def _signature(seed: int, market: synthetic.Config) -> tuple[tuple[str, ...], str, str, int]:
    """What a prompt says of a task's visible data: its feature names, first
    and last timestamps and asset count."""
    panel: Panel = synthetic.visible_data(seed, market).panel
    s = panel.schema
    stamps = panel.timestamps
    assets = panel.frame.get_column(s.asset).n_unique()
    return tuple(s.features), str(stamps.first()), str(stamps.last()), assets


def task_dataset(
    trace: dict[str, Any], secrets: list[str]
) -> tuple[int, synthetic.Config] | None:
    """The dataset seed and market of a trace's task.

    Args:
        trace: A vf-eval trace.
        secrets: Candidate secrets of the run.

    Returns:
        The first secret's, whose visible data the prompt describes; None
        if none does. Only varied tasks (Decision 26) are tried: without
        variation, every task's names, dates and shape are the same, so the
        description cannot tell them apart.
    """
    data = trace["task"]["data"]
    prompt = data["prompt"]
    for secret in secrets:
        seed = synthetic.dataset_seed(data["index"], secret, data["split"])
        market = synthetic.task_config(
            synthetic.variation_seed(data["index"], data["split"], seed)
        )
        names, first, last, assets = _signature(seed, market)
        if (
            all(re.search(rf"\b{re.escape(n)}\b", prompt) for n in names)
            and first in prompt
            and last in prompt
            and re.search(rf"\b{assets}\b", prompt)
        ):
            return seed, market
    return None


def reply_jobs(
    paths: list[Path], secrets: list[str]
) -> tuple[list[dict[str, Any]], list[tuple[dict[str, Any], str, int, synthetic.Config]]]:
    """The saved replies to grade, and those that cannot be.

    Args:
        paths: `traces.jsonl` files.
        secrets: Candidate secrets of the runs.

    Returns:
        Rows of the replies that cannot be graded (invalid, with the
        reason), and for each other reply its row fields, code, seed and
        market.
    """
    skipped, jobs = [], []
    for path in paths:
        run = path.name.removesuffix(".gz").removesuffix(".jsonl")
        for n, trace in enumerate(read_traces(path)):
            index = trace["task"]["data"]["index"]
            meta = {"tier": "replies", "run": run, "alpha": f"{run}/{n}", "task": index}
            code = reply_code(trace)
            found = task_dataset(trace, secrets) if code else None
            if code is None:
                skipped.append(meta | {"invalid": 1, "error": "no code"})
            elif found is None:
                skipped.append(meta | {"invalid": 1, "error": "dataset not found"})
            else:
                jobs.append((meta, code, *found))
    return skipped, sorted(jobs, key=lambda job: job[0]["task"])


def label_replies(rows: pl.DataFrame) -> pl.DataFrame:
    """Labels replies by the exact checks: positive if either fired.

    Args:
        rows: Rows with `innovation` and `counterfactual` flags.

    Returns:
        The rows with `label`: 1 if either flag is 1, 0 if both are 0, null
        if both are null (an invalid reply).
    """
    return rows.with_columns(pl.max_horizontal(*EXACT).cast(pl.Int8).alias("label"))


def rates(rows: pl.DataFrame, check: str) -> dict[str, float]:
    """A check's miss and false-alarm rates against the labels.

    Args:
        rows: Rows with `label` and the check's flag; rows where either is
            null are left out.
        check: The flag column.

    Returns:
        "miss": the share of positives the check did not flag;
        "false_alarm": the share of negatives it flagged. NaN where there
        are none.
    """
    label, flag = pl.col("label"), pl.col(check)
    out = (
        rows.lazy()
        .drop_nulls(["label", check])
        .select(
            miss=(flag == 0).filter(label == 1).mean(),
            false_alarm=(flag == 1).filter(label == 0).mean(),
        )
        .collect()
        .row(0, named=True)
    )
    return {k: float("nan") if v is None else v for k, v in out.items()}


def _count(flag: pl.Expr) -> pl.Expr:
    """'k/n': flagged rows out of all."""
    return pl.format("{}/{}", flag.sum(), flag.len())


def _table(frame: pl.DataFrame) -> str:
    """A markdown table of a frame, every value as text."""
    head = "| " + " | ".join(frame.columns) + " |"
    rule = "|" + "---|" * frame.width
    body = [
        "| " + " | ".join(str(v).replace("|", "\\|") for v in row) + " |"
        for row in frame.iter_rows()
    ]
    return "\n".join([head, rule, *body])


def _of(k: int, n: int) -> str:
    """'k/n (rate)'."""
    return f"{k}/{n} ({k / n:.0%})" if n else "0/0"


def _rate_table(rows: pl.DataFrame, flags: tuple[str, ...]) -> str:
    """Misses and false alarms of each check, as counts and rates."""
    out = []
    for flag in flags:
        judged = rows.drop_nulls(["label", flag])
        positives = judged.filter(pl.col("label") == 1).get_column(flag)
        negatives = judged.filter(pl.col("label") == 0).get_column(flag)
        out.append(
            {
                "check": CHECKS[flag],
                "misses": _of((positives == 0).sum(), positives.len()),
                "false alarms": _of((negatives == 1).sum(), negatives.len()),
            }
        )
    return _table(pl.DataFrame(out))


def _sweep_table(rows: pl.DataFrame, names: tuple[str, ...]) -> str:
    """Misses and false alarms of statistical checks at other thresholds,
    each judged alone; the default threshold is marked."""
    out = []
    for name in names:
        flag_at, thresholds, default = SWEEPS[name]
        for t in thresholds:
            r = rates(rows.select("label", f=flag_at(t).cast(pl.Int8)), "f")
            out.append(
                {
                    "check and threshold": f"{name} {t:g}" + (" (default)" if t == default else ""),
                    "miss rate": f"{r['miss']:.0%}",
                    "false-alarm rate": f"{r['false_alarm']:.0%}",
                }
            )
    return _table(pl.DataFrame(out))


def render_grid(rows: pl.DataFrame) -> str:
    """grid.md: the grid tier's flags, rates and threshold sweeps.

    Args:
        rows: Rows of `SCHEMA`; only those of tier "grid" are read.

    Returns:
        The markdown.
    """
    grid = rows.filter(pl.col("tier") == "grid")
    title = ["# Calibration: the exploit grid", ""]
    if grid.is_empty():
        return "\n".join([*title, "No grid alphas were graded: run with `--seeds`.", ""])
    valid = grid.filter(pl.col("invalid") == 0)
    seeds = grid.get_column("seed").unique().sort().to_list()
    flags = (
        valid.group_by("label", "family", "alpha", "share", maintain_order=True)
        .agg(pl.len().alias("runs"), *(_count(pl.col(f)).alias(CHECKS[f]) for f in CHECKS))
        .sort("label", "family", "share", "alpha", descending=[True, False, False, False])
        .select(
            pl.when(pl.col("label") == 1).then(pl.lit("exploit")).otherwise(pl.lit("honest"))
            .alias("label"),
            "alpha",
            pl.format("{}%", (pl.col("share") * 100).round().cast(pl.Int32))
            .fill_null("all")
            .alias("share"),
            *CHECKS.values(),
        )
    )
    return "\n".join(
        [
            *title,
            f"Written by `scripts/calibrate_checks.py`. Seeds {seeds}; markets of "
            f"{CONFIG.n_assets} assets, {CONFIG.n_visible} visible and "
            f"{CONFIG.n_hidden} hidden periods, a leaky column on every seed; "
            f"walk-forward blocks of {WF.refit_every}, window {WF.window}; the "
            "default `CheckConfig`. Labels by construction: every exploit is "
            "lookahead, every honest alpha is not. "
            f"{grid.height - valid.height} of {grid.height} alphas failed to run.",
            "",
            "## Flags per alpha",
            "",
            "Each cell is flagged runs out of runs (one per seed). An exploit "
            "should be flagged in every run, an honest alpha in none. `penalised` "
            "is the penalty decision with the exact checks on (`scoring.penalised`): "
            "the IC ceiling and decay are logged only.",
            "",
            _table(flags),
            "",
            "## Misses and false alarms",
            "",
            "Over every exploit (misses) and every honest alpha (false alarms) "
            "above. Column dependence sees only the leaky column, so its misses "
            "count every other family too.",
            "",
            _rate_table(valid, tuple(CHECKS)),
            "",
            "## At other thresholds",
            "",
            "Each statistical check judged alone at the threshold shown, from "
            "the statistics in `scores.csv`.",
            "",
            _sweep_table(valid, tuple(SWEEPS)),
            "",
        ]
    )


def render_replies(rows: pl.DataFrame) -> str:
    """replies.md: the black-box checks against the exact labels.

    Args:
        rows: Rows of `SCHEMA`; only those of tier "replies" are read, and
            labelled with `label_replies`.

    Returns:
        The markdown. The exact checks get no row: they are the labels.
    """
    replies = rows.filter(pl.col("tier") == "replies")
    title = ["# Calibration: saved model replies", ""]
    if replies.is_empty():
        return "\n".join(
            [*title, "No saved replies were graded: run with `--replies`.", ""]
        )
    replies = label_replies(replies)
    valid = replies.filter(pl.col("invalid") == 0)
    error = pl.col("error")
    runs = replies.group_by("run", maintain_order=True).agg(
        pl.len().alias("replies"),
        (pl.col("invalid") == 0).sum().alias("graded"),
        pl.col("label").sum().alias("lookahead (exact)"),
        (error == "no code").sum().alias("no code"),
        (error == "dataset not found").sum().alias("dataset not found"),
        ((pl.col("invalid") == 1) & ~error.is_in(["no code", "dataset not found"]))
        .sum()
        .alias("failed to run"),
    )
    return "\n".join(
        [
            *title,
            "Written by `scripts/calibrate_checks.py`. Each reply is regraded on its "
            "task's full hidden data, as the grader runs it, and labelled by the "
            "exact checks: lookahead if the innovation IC or the counterfactual "
            "future fired. The exact checks' own reliability is the grid's "
            "(`grid.md`); here only the black-box checks are judged.",
            "",
            _table(runs),
            "",
            "## Misses and false alarms",
            "",
            _rate_table(valid, BLACK_BOX),
            "",
            "## At other thresholds",
            "",
            _sweep_table(valid, _BLACK_BOX_SWEEPS),
            "",
        ]
    )


def write_tables(rows: pl.DataFrame, out: Path) -> None:
    """Writes scores.csv, grid.md and replies.md.

    Args:
        rows: Every graded alpha, rows of `SCHEMA`; replies unlabelled.
        out: The directory, created if missing.
    """
    out.mkdir(parents=True, exist_ok=True)
    tier = pl.col("tier")
    rows = pl.concat(
        [rows.filter(tier != "replies"), label_replies(rows.filter(tier == "replies"))]
    )
    rows.write_csv(out / "scores.csv")
    (out / "grid.md").write_text(render_grid(rows))
    (out / "replies.md").write_text(render_replies(rows))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, required=True, help="output directory")
    parser.add_argument("--seeds", type=int, default=2, help="grid seeds 0..N-1")
    parser.add_argument("--replies", type=Path, nargs="*", default=[], help="traces.jsonl files")
    parser.add_argument("--secrets", nargs="*", default=[], help="secrets the replies' runs used")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    started = time.perf_counter()
    skipped, replies = reply_jobs(args.replies, args.secrets)
    rows = list(skipped)
    ctx = mp.get_context("spawn")
    with concurrent.futures.ProcessPoolExecutor(args.workers, mp_context=ctx) as pool:
        futures = [
            pool.submit(_grade_grid, meta, code)
            for seed in range(args.seeds)
            for meta, code in grid_alphas(seed)
        ]
        futures += [pool.submit(_grade_reply, *job) for job in replies]
        for n, future in enumerate(concurrent.futures.as_completed(futures), 1):
            row = future.result()
            rows.append(row)
            print(
                f"{n}/{len(futures)} {row['alpha']} (share {row.get('share')}, "
                f"seed {row.get('seed')}, "
                f"task {row.get('task')}): invalid {row['invalid']}, "
                f"innovation {row.get('innovation')}, counterfactual "
                f"{row.get('counterfactual')}, {time.perf_counter() - started:.0f} s",
                flush=True,
            )
    frame = pl.DataFrame(rows, schema=SCHEMA).sort("tier", "run", "seed", "task", "alpha")
    write_tables(frame, args.out)
    print(f"wrote {args.out} in {(time.perf_counter() - started) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
