# `analyze` Tool Implementation Plan

**Goal:** Give the tools taskset an `analyze(code, columns)` tool that reports fixed per-feature diagnostics on the visible data, make backtests scarce (3) and research cheap (20 analyses, 40 turns), and add a Method section to both prompts.

**Spec:** `docs/superpowers/specs/2026-11-28-analyze-tool-design.md`. Recorded in the build spec as Decision 31.

**Branch:** `feature/analyze-tool`, off `design/analyze-tool`.

## Global constraints

- Polars only and idiomatic (`group_by().agg()`, `.over()`, lazy frames); no numpy in the new module; Google style; no `from __future__ import annotations`, no `math.nan`.
- `quantenv/` stays generic: the diagnostics take a frame and column names, and know nothing of the simulator.
- Agent code runs only in `quantenv.sandbox`, through a scoring worker, as for `check` and `backtest`.
- `analyze` reports no Sharpe, P&L or portfolio numbers, no per-asset values, no raw rows.
- Tests that run agent code in a subprocess are marked `slow`.

## Task 1: `quantenv/analysis.py` (generic diagnostics)

- `MAX_COLUMNS = 8`, `DECAY_HORIZONS = (1, 2, 5, 10, 20)`, `QUANTILES = 5`.
- `FeatureStats` dataclass per column: IC mean, SE, t, timestamps; IC per one-year block; IC decay by horizon; rank autocorrelation at lag 1; turnover per quintile; per-quintile mean target and SE (bp); spread Q5−Q1 and SE; monotone; null share.
- `Analysis` dataclass: the stats, and the mean pairwise cross-sectional rank correlations.
- `analyze(frame, columns, target, timestamp, asset, periods_per_year)`: validates the columns (known, not a key or the target, numeric, at most `MAX_COLUMNS`, at least one, no repeats), raising `ValueError`; casts each to Float64 with non-finite as null.
- IC decay reuses `checks.ic_profile` (a `Run` whose predictions are the feature), dropping the last h − 1 timestamps at horizon h.
- IC by year uses the same consecutive-block rule as `metrics.performance`.
- `format_report(analysis)`: the fixed-size text the tool returns.
- Tests (`tests/test_analysis.py`, fast): a planted-IC feature reads near its IC and a noise one near 0 with a sensible SE; conditional expectation is monotone for a signal; turnover is 0 for a constant ranking and about 0.8 for an independent one; autocorrelation 1 for a static ranking; coverage counts nulls; pair correlation of a column with its negation is −1; errors for unknown, key, target, too many, non-numeric columns; works with a Datetime timestamp and other column names.

## Task 2: `scoring.analyze`

- Runs in `run_isolated`: load the data, open one sandbox session sized for the rows `features` gets, `walkforward.engineer`, then join the target by row (rows are validated equal) and call `analysis.analyze`. Column errors become `AlphaError`, so the toolset reports them as it reports failing code.
- Slow test: a column alpha's analysis matches the direct analysis; an unknown column raises `AlphaError`.

## Task 3: toolset and budgets

- `research.py`: `BACKTEST_BUDGET = 3`, `ANALYSIS_BUDGET = 20`; `ResearchConfig.analyses`; `ResearchState.analyses_used` (published); `analyze` tool counts every call that runs, including failed ones; refused past its budget or after `submit`; does not touch the backtest budget.
- `taskset.py`: `MAX_TURNS = 40`; `analyses_used` metric; prompt Tools line for `analyze` with its budget.
- Fast tests through the toolset with `sandbox_user=None`: budget counting, refusal after budget, refusal after submit, error counts.

## Task 4: prompts

- `METHOD_TOOLS` and `METHOD_NOTOOLS` sections from the design text; the no-tools one without the `analyze` and backtest lines.
- Example grows to two features and an IC-weighted `fit`, still with "COLUMN"; update the example tests.

## Task 5: docs, version, image

- Build spec: tool table row, code layout line, Decision 31.
- `pyproject.toml` 0.1.13 → 0.1.14, `uv lock`; task image tag 0.1.5 → 0.1.6 wherever the local build is named (taskset `IMAGE`, Dockerfile, CI, READMEs, Publishing). Registry references in `runs/prime-rl/` stay on the pushed 0.1.5 until the owner pushes 0.1.6. No image push, no Hub release.

## Task 6: verify and ship

- `uv run pytest -q` and `uv run pytest -q -m ""` (sandbox tests as root where possible).
- Push, open a PR when CI is green; do not merge.
