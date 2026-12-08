"""Calibrates the lookahead checks against exact labels.

Grades a labelled corpus with every check scoring runs (spec, Decisions 33
and 34) and writes each check's misses and false alarms. Two tiers, so that no check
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
  A reply whose trace carries a score with evidence (`info.score`, schema 2)
  is judged from it, with no regrading. Any other runs in `quantenv.sandbox`,
  on each task's full hidden data with the default walk-forward, as the
  grader runs it.

Writes to `--out`:
- scores.csv: one row per graded alpha: `tier`, `label`, the alpha and its
  family, gate share, seed or task, each check's flag (named as in
  `checks.CHECKS`), the penalty decision, the IC at lag 1 and every check's
  evidence as JSON (`scoring.Score.evidence`), to re-threshold without
  regrading.
- grid.md: flags per family, share and negative; misses and false alarms
  per check; misses and false alarms of the statistical checks at other
  thresholds, each by calling the check's `fires` with that threshold.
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
import multiprocessing as mp
import re
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import polars as pl

import exploits
from quant_research_notools.taskset import extract_code
from quantenv import baselines, checks, judge, scoring, walkforward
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
REGISTRY = {check.name: check for check in checks.CHECKS}

# Each flag's name in the tables; "flagged" is the penalty decision
# (`judge.judge`).
LABELS = {
    "innovation": "innovation IC",
    "counterfactual": "counterfactual future",
    "lookahead": "truncation",
    "used_leak": "column dependence",
    "implausible_ic": "IC ceiling",
    "smooth_decay": "smooth decay",
    "memory_decay": "memory decay",
    "flagged": "penalised",
}
EXACT = tuple(c.name for c in checks.CHECKS if c.kind == "exact")
BLACK_BOX = tuple(c.name for c in checks.CHECKS if c.kind != "exact")

# Each statistical check judged alone at other thresholds: the check, the
# `Thresholds` field varied (the others at their defaults), and the values.
SWEEPS = {
    "innovation IC, dense: max |z| >=": (
        "innovation", "innovation_z", (3.0, 3.5, 4.0, 5.0, 6.0)
    ),
    "innovation IC, sparse: min p * lags <": (
        "innovation", "innovation_tail_p", (1e-3, 1e-6, 1e-9, 1e-12)
    ),
    "IC ceiling: max |IC| >=": (
        "implausible_ic", "max_ic", (0.03, 0.04, 0.05, 0.07, 0.1)
    ),
    "smooth decay: z >": ("smooth_decay", "decay_z", (2.0, 3.0, 4.0, 5.0, 6.0)),
    "memory decay: z >": ("memory_decay", "memory_z", (3.0, 4.0, 5.0, 6.0, 8.0)),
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
    **{check.name: pl.Int8 for check in checks.CHECKS},
    "flagged": pl.Int8,
    "exact_checks": pl.Int8,
    "ic": pl.Float64,
    "evidence": pl.String,
    "seconds": pl.Float64,
}


def score_row(
    score: dict[str, Any], thresholds: checks.Thresholds = CHECK_CONFIG.thresholds
) -> dict[str, Any]:
    """The row fields of a score: its verdict and its evidence.

    Args:
        score: A `scoring.Score` as a dict, also after a trip through JSON.
        thresholds: What to judge the evidence against.

    Returns:
        The fields of `SCHEMA` the score decides; an invalid score has its
        error and no flags.
    """
    if score["invalid"]:
        return {"invalid": 1, "error": score["error"]}
    verdict = judge.judge(score, thresholds)
    return {
        "invalid": 0,
        "error": "",
        **verdict.flags,
        "flagged": verdict.flagged,
        "exact_checks": verdict.exact,
        "ic": judge.ic_profile(score).get(1, float("nan")),
        "evidence": json.dumps(score["evidence"]),
    }


def grade(
    runner: walkforward.Runner,
    data: EvalData,
    wf: walkforward.WalkForward,
    config: checks.CheckConfig = CHECK_CONFIG,
) -> dict[str, Any]:
    """Grades an alpha as scoring does, in this process.

    Args:
        runner: Runs the alpha.
        data: Synthetic data: it must carry both exact-check inputs,
            `innovation` and `redraw`.
        wf: Walk-forward settings.
        config: Check settings.

    Returns:
        `score_row` of the score `scoring.score_data` gives, with the
        seconds it took.
    """
    started = time.perf_counter()
    try:
        score = scoring.score_data(runner, data, wf, config.measurement, 0.0)
    except AlphaError as e:
        row = {"invalid": 1, "error": str(e)}
    else:
        row = score_row(dataclasses.asdict(score), config.thresholds)
    return row | {"seconds": time.perf_counter() - started}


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
    # The carrier the exploits gate a leak into: an honest alpha whose
    # strength does not matter, as a `predict` expression.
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
        "oracle": baselines.oracle_code(truth, CONFIG.schema, CONFIG.n_visible),
        # The true weights on the raw columns: honest, weaker than the
        # oracle on the realistic market.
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
    """The saved replies to grade, and those that need none.

    Args:
        paths: `traces.jsonl` files.
        secrets: Candidate secrets of the runs.

    Returns:
        Rows of the replies that are done: those that cannot be graded
        (invalid, with the reason) and those whose trace holds a score with
        evidence (judged as it is, no regrading); and for each other reply
        its row fields, code, seed and market.
    """
    done, jobs = [], []
    for path in paths:
        run = path.name.removesuffix(".gz").removesuffix(".jsonl")
        for n, trace in enumerate(read_traces(path)):
            index = trace["task"]["data"]["index"]
            meta = {"tier": "replies", "run": run, "alpha": f"{run}/{n}", "task": index}
            code = reply_code(trace)
            score = (trace.get("info") or {}).get("score") or {}
            found = task_dataset(trace, secrets) if code and "schema" not in score else None
            if code is None:
                done.append(meta | {"invalid": 1, "error": "no code"})
            elif "schema" in score:
                done.append(meta | score_row(score))
            elif found is None:
                done.append(meta | {"invalid": 1, "error": "dataset not found"})
            else:
                jobs.append((meta, code, *found))
    return done, sorted(jobs, key=lambda job: job[0]["task"])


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
                "check": LABELS[flag],
                "misses": _of((positives == 0).sum(), positives.len()),
                "false alarms": _of((negatives == 1).sum(), negatives.len()),
            }
        )
    return _table(pl.DataFrame(out))


def _fires_at(rows: pl.DataFrame, check: str, field: str, t: float) -> pl.Series:
    """Whether a check fires on each row's evidence with one threshold varied.

    Args:
        rows: Rows with `evidence` (JSON).
        check: The check's name.
        field: The `checks.Thresholds` field to vary.
        t: Its value; the other thresholds are the defaults.

    Returns:
        1 or 0 per row; null where the check had no evidence.
    """
    thresholds = dataclasses.replace(CHECK_CONFIG.thresholds, **{field: t})
    flags = []
    for text in rows.get_column("evidence"):
        evidence = json.loads(text) if text else {}
        flags.append(
            int(REGISTRY[check].fires(evidence[check], thresholds)) if check in evidence else None
        )
    return pl.Series("f", flags, dtype=pl.Int8)


def _sweep_table(rows: pl.DataFrame, names: tuple[str, ...]) -> str:
    """Misses and false alarms of statistical checks at other thresholds,
    each judged alone; the default threshold is marked."""
    out = []
    for name in names:
        check, field, thresholds = SWEEPS[name]
        default = getattr(CHECK_CONFIG.thresholds, field)
        for t in thresholds:
            flags = rows.select("label").with_columns(_fires_at(rows, check, field, t))
            r = rates(flags, "f")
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
        .agg(pl.len().alias("runs"), *(_count(pl.col(f)).alias(LABELS[f]) for f in LABELS))
        .sort("label", "family", "share", "alpha", descending=[True, False, False, False])
        .select(
            pl.when(pl.col("label") == 1).then(pl.lit("exploit")).otherwise(pl.lit("honest"))
            .alias("label"),
            "alpha",
            pl.format("{}%", (pl.col("share") * 100).round().cast(pl.Int32))
            .fill_null("all")
            .alias("share"),
            *LABELS.values(),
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
            "is the penalty decision with the exact checks on (`judge.judge`): "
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
            _rate_table(valid, tuple(LABELS)),
            "",
            "## At other thresholds",
            "",
            "Each statistical check judged alone at the threshold shown, from "
            "the evidence in `scores.csv`, the other thresholds and conditions at "
            "their defaults.",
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
    rows, replies = reply_jobs(args.replies, args.secrets)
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
