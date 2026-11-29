# `analyze`: feature research for the tools taskset

Status: agreed in conversation on 28 November 2026; to be planned and built.

## Intent

The tools taskset is for **training** a model to research alphas the way a
quant researcher does: study candidate features first (IC, decay,
conditional expectation, turnover), combine them, and backtest rarely. Today
`backtest(code)` is the only tool that looks at the data, so the cheapest
strategy is to tweak an alpha and backtest it again and again, which fits the
visible Sharpe rather than doing research.

The prior art is the user's own AlphEx (`AlphEx/analytics`, pandas,
alphalens-style): IC by horizon, mean return by quantile, rank
autocorrelation, quantile turnover, conditional expectation
`E[y | x bin]` (`compute_conditional_expectation_quantile`).

## Goals

- A new tool, `analyze(code, columns)`, that reports per-feature diagnostics
  on the visible data.
- A budget that makes research cheap and backtests scarce.
- Prompt guidance on what each `Alpha` method is for and where it goes wrong.

## Non-goals and anti-goals

- No free Python console. The diagnostics are fixed.
- `analyze` reports no Sharpe, P&L or portfolio numbers. Those stay with
  `backtest`, so `analyze` cannot stand in for one.
- No per-asset output and no raw rows. The output is a fixed-size summary.
- No holdout inside the visible data (decided: the hidden periods are the
  holdout, and RL penalises overfitting through them).
- The guidance must not prescribe a recipe ("use ridge on X"). It names what
  each method is for and its usual mistakes.
- The no-tools taskset gets the Method section only; it stays one reply.

## Decisions

### The tool

`analyze(code: str, columns: list[str]) -> str`

- `code` defines an `Alpha` subclass, as for `backtest`. Only its `features`
  method runs, once, on the visible panel, in the sandbox, exactly as in a
  walk-forward run (causal, no `fwd_return` handed to agent code). The
  engineered frame is joined to the target afterwards, outside agent code.
- `columns`: the columns of the engineered frame to report; at most 8 per
  call (builder's call on the exact cap). Unknown column or failing code:
  the error, as `check` reports one, and the call still counts.
- Budget: 20 calls per episode, separate from backtests.

Report, per column:

- Rank IC against `fwd_return`: mean, standard error, t, timestamps used.
- IC by calendar year (or by consecutive one-year blocks, as `backtest`
  does for Sharpe): each value, min and max.
- IC decay: rank IC of the feature at t against the one-period return h
  steps ahead (the target shifted per asset), for h = 1, 2, 5, 10, 20, with
  the last h timestamps dropped. This is what `quantenv.checks.ic_profile`
  computes for the checks; reuse it. Label it "IC decay", not horizon
  returns.
- Rank autocorrelation at lag 1 (cross-sectional rank of the feature at t
  against t-1, per asset, averaged).
- Quantile turnover: per quintile, the share of its assets that leave it by
  the next timestamp.
- Conditional expectation: cross-sectional quintiles per timestamp, mean
  `fwd_return` per quintile in bp with standard error, the Q5-Q1 spread with
  its standard error, and whether it is monotone.
- Coverage: share of null values.

And once per call: the mean cross-sectional rank correlation between each
pair of the columns.

Every estimate shows its standard error, so the model learns that an IC near
0.01 on this data is usually noise (the planted signals are near 0.02).

Illustrative output:

```
mom_20
  Rank IC vs fwd_return:  0.018 ± 0.004   (t = 4.5, 1,800 timestamps)
  IC by year:             0.021  0.009  0.024  0.017   (min 0.009, max 0.024)
  IC decay:  h=1 0.018 | 2 0.015 | 5 0.010 | 10 0.004 | 20 0.001
  Rank autocorrelation (lag 1): 0.94
  Quantile turnover (per step):  Q1 0.08 | Q2 0.15 | Q3 0.17 | Q4 0.15 | Q5 0.07
  Conditional expectation (quintiles, mean fwd_return, bp):
     Q1 -2.1 ± 0.6 | Q2 -0.8 ± 0.6 | Q3 0.1 ± 0.6 | Q4 0.9 ± 0.6 | Q5 2.4 ± 0.6
     spread Q5-Q1 4.5 ± 0.9, monotone
  Coverage: 2% null
Correlation between columns: mom_20 / rev_3 -0.31
```

Task markets plant no leak (`DEFAULT_CONFIG.no_leak_prob = 1.0`), so no
diagnostic needs hiding.

### Budgets

- `analyze`: 20 calls.
- `backtest`: 3 (was `BUDGET = 10`).
- Turns: 40 (was `MAX_TURNS = 30`), since every `analyze` call is a turn.

### Prompt

A new Method section in the tools prompt (and, without the `analyze` lines,
in the no-tools prompt):

```
## Method

Research features first, then combine them, then backtest.

- `features`: build candidate signals from past rows. Per asset over time,
  use `.over("asset")`: rolling means, ewm, lags of `ret`, volatility.
  Across assets at one timestamp, use `.over("timestamp")`: ranks or
  z-scores, so assets are comparable. Check each candidate with
  `analyze` before using it: its IC and standard error, how fast its IC
  decays, whether its conditional expectation is monotone, and how much it
  turns over.
- `fit`: learn how to combine the features on the training rows. Rank the
  target per timestamp before fitting; outliers in raw returns dominate a
  fit. Keep the model small and shrink weights (for example a ridge, or
  IC-weighted features). Correlated features carry the same signal twice.
- `predict`: return the combined score. Rank it per timestamp so that one
  asset cannot dominate, and keep nulls under the limit.

Backtests are few: use them to check a combined alpha, not to search for
one.
```

The Tools section gets an `analyze` line (what it reports, that it uses no
backtest, its budget). The structural example grows to two features and an
IC-weighted `fit`, still with "COLUMN" placeholders so it cannot be pasted.

## Constraints

- Project rules in `CLAUDE.md`: polars only and idiomatic, Google style, no
  `from __future__ import annotations`, no `math.nan`.
- `quantenv/` stays generic: the diagnostics go in a new `quantenv` module
  that takes column names as arguments and knows nothing of the simulator.
  The toolset (`environments/quant_research/servers/research.py`) calls it.
- Agent code runs only in the sandbox (`quantenv.sandbox`), as for `check`
  and `backtest`.
- Read `docs/Quant research eval build spec.md` first; record this as a new
  decision there, and bump the environment version. A change to code the
  task image runs needs a new image tag; pushing images and Hub releases
  needs the owner's go-ahead.
- Tests: grading and sandbox tests are marked `slow` (skipped by default,
  run by CI with `-m ""`).

## Approaches considered

1. **Fixed diagnostics with budgets (chosen).** Same visible period as
   `backtest`; cheap research, scarce backtests.
2. Holdout inside the visible data: `analyze` on the first ~70%, `backtest`
   on the rest. Rejected: noisier estimates, and the hidden periods already
   are the holdout.
3. Free analysis console. Rejected: unconstrained, invites fitting the
   visible data, unbounded output.

## Left to the builder

- Module and function names, the exact column cap, report formatting
  details, how `features` is run through the sandbox (reuse the walk-forward
  path that produces `Run.engineered` if it fits).
- Whether `check` stays as a separate optional tool.
