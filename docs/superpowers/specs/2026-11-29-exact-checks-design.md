# Exact lookahead checks on synthetic data

Status: agreed in conversation on 29 November 2026; to be planned and built.

## Intent

Every check today is black-box: it watches how an alpha behaves when the
data is cut (`truncation`), a suspect column is shuffled
(`column_dependence`) or the IC profile looks wrong (`implausible_ic`,
`smooth_decay`, `memory_decay`). On synthetic data we own the generating
process, so we can test an alpha against what is unpredictable by
construction. That gives two things:

1. **A stronger reward.** Exact checks catch lookahead the black-box checks
   miss, so the grader penalises it.
2. **Calibration.** With exact labels we can measure each black-box check's
   misses and false alarms, and set its thresholds from data, starting with
   the decay checks.

Order of work in the project: first the prime eval of OpenRouter models,
then RL training on synthetic data. This design serves the eval first; the
grader is the one RL will use, unchanged. Real data is far off and out of
scope, except that `quantenv` must stay generic so nothing here blocks it.

## Goals

- Two exact checks, run when the data source supplies their inputs:
  - **Innovation IC**: the alpha's predictions must not correlate with the
    part of the target that is unpredictable at t.
  - **Counterfactual future**: the alpha's predictions up to t must not
    change when everything after t is redrawn.
- On synthetic data the grader penalises the exact checks, truncation and
  column dependence. The IC-profile checks (`implausible_ic`, the IC
  ceiling, and the decay checks) are logged, not penalised: the exact
  checks cover what they guess at, and they are kept for real data.
- Every check's own flag is a metric of every graded reply, so evals record
  where checks disagree.
- An offline calibration script: grade a labelled corpus with every check
  and write a table of misses and false alarms per check and threshold.

## Non-goals and anti-goals

- No real-data path. No approximation of the exact checks for real data.
- No change to the penalty size: any check that fires costs the same as
  today (-1.5 under `ic_reward`), so a model learns "don't cheat", not which
  detector is stricter.
- The innovation column and the redraw must never reach agent code, and the
  redraw's seed must not be learnable, like `EvalData.check_seed`.
- No new thresholds chosen by hand for the decay checks: they are left as
  they are, logged, and recalibrated from the script's table later.
- No RL-specific code.

## Decisions

### Where the knowledge lives

The synthetic source attaches what only it knows to `EvalData`, as it
already does with `suspects` (`quantenv/panel.py`,
`quantenv/sources/synthetic.py:hidden_data`). Two new optional fields:

- `innovation`: for each (timestamp, asset) of the scored periods, the
  **idiosyncratic** shock in the target at t: the `_IDIO` draw in
  `_target`. Every other term of the target (the signal terms, the
  `ret_signal` term built from earlier shocks, `_STRENGTH`, `_VOL`) is
  known at t. The common factor shocks `_F{j}` are left out on purpose:
  they are shared across assets, so a prediction correlated with beta
  would correlate with them in each period (with the sign of that
  period's factor shock) without any lookahead, and the per-period test
  below would raise false alarms. Lookahead through `fwd_return`, `ret` or
  a leaky column carries the idiosyncratic shock, so nothing is lost. Kept
  as a separate frame keyed by timestamp and asset, **not** a panel
  column, so it cannot reach agent code by accident.
- `redraw`: a function of a cut timestamp t that returns the hidden panel
  with the same draws up to and including t and fresh draws after it. The
  generator draws its shocks as whole arrays (`_draws`), so this replaces
  the draws after t; features are AR(1) recursions, so their past is
  unchanged. The boundary must put the target's own shock at t (and hence
  the leaky feature at t, on a leaky market) on the "after" side, so a leak
  shows as a change at t. Seeded from `check_seed`.

Real-data sources leave both None, and the exact checks stay idle, as
`column_dependence` does without suspects.

### The checks (`quantenv/checks.py`, generic)

- `innovation_ic(run, innovation, lags, ...)`: the rank correlation, per
  scored timestamp t and per lag h = 1..k (`k = CheckConfig.profile_lags`),
  between the predictions at t and the idiosyncratic shock h-1 steps
  after t's own (h = 1 is the target's shock; h = 2 the next one, which
  `ret.shift(-2)` reads; and so on). Free: it reuses the base run's
  predictions.

  The null is exact and distribution-free. The shocks at and after t are
  independent of everything known at t and iid across assets, so under
  honesty each per-period rank correlation is that of a random
  permutation, whatever the tails of the returns. Two tests per lag, both
  one-sided:

  - **Dense**: the mean over timestamps, as a z test (threshold in
    `CheckConfig`, starting near `dependence_z = 4`). Catches lookahead
    spread over many timestamps.
  - **Sparse**: the number of timestamps whose per-period correlation
    exceeds a high quantile of the permutation null (e.g. z > 4), against
    a binomial with that tail probability. Honest: about 0.03 such
    timestamps in 1,000. A leak on 2% of timestamps that reads a shock
    directly gives tens. Catches `sparse_next`, `sparse_after`,
    `block_tail` and the plateau, which the mean test misses (5% of
    timestamps sit near z = 3).

  The thresholds are corrected for the number of lags tested.
- `counterfactual_future(sandbox, redraw, base, cuts, ...)`: for each cut
  t, run the alpha on the redrawn panel and compare its predictions at
  timestamps up to t with the base run's; any difference beyond float
  rounding (`same_period_ranks` tolerance) flags. Deterministic. Cuts drawn
  like truncation's (`cut_points`), same count (`n_cuts`).

  A cut only sees lookahead that crosses it, so this check is **not** the
  answer to sparse leaks (a leak gated to 2% of timestamps crosses one of 8
  cuts about 15% of the time); the sparse test above is. Its own job is
  the class no other check covers: alphas that detect a probe. The panel
  keeps its shape and timestamps, so unlike truncation an alpha cannot
  tell the probe from `df.height` or the last timestamp, and it catches
  dense lookahead and whole-sample statistics (which change every
  prediction) with certainty.

Acceptance: the exact checks **between them** fire on every exploit
family in `tests/test_exploits.py`, on several seeds, and both stay quiet
on the oracle and the honest baselines. Per check: `innovation_ic` fires
on every family; `counterfactual_future` fires on dense lookahead,
whole-sample normalisation and a truncation-detecting alpha (a new
exploit to add: honest when the panel looks cut, reads ahead otherwise).

Both take column names or callables, never simulator internals.

### Scoring

`_score_worker` adds the counterfactual runs to the pipeline's run count
(base + column dependence + truncation cuts + counterfactual cuts), roughly
doubling grading time on synthetic data. Accepted: it costs eval wall-clock
and sandbox time. `scoring_timeout` must grow to match.

`Score` keeps its penalised flags and gains the exact ones:

- penalised: `used_leak`, `lookahead`, and new `innovation` and
  `counterfactual`;
- logged only, when the exact checks ran: `implausible_ic` (now only the
  IC ceiling) and new `decay`, split out of today's `implausible_ic`,
  which currently folds in `smooth_decay` and `memory_decay`.

The rule is generic, not "if synthetic": the IC-profile flags count
toward the penalty only when the data supplied no exact-check inputs
(`EvalData.innovation` is None). On synthetic data they are logged; on
real data, later, they penalise as today, at thresholds calibrated here.
`Score` therefore records whether the exact checks ran.

`reward.ic_reward` and the main reward penalise the new flags exactly as
the old ones. The tasksets' `outcome` metrics report every flag, so an eval
holds the disagreement data. (Hosted Training drops NaN metrics: every
flag is 0 or 1.)

### Calibration script (`scripts/`)

Grades a labelled corpus with every check and writes, per check and
threshold, misses and false alarms against the exact labels.

Labels come in two tiers, so no check grades itself:

- **The exploit grid** (ground truth by construction). Positives: the
  exploit families in `tests/test_exploits.py` (block tail, sparse next,
  sparse after, plateau) and the truncation-detecting alpha, over a grid
  of leak strength, sparsity and seed. Negatives: the oracle and the
  baselines. Every check, the exact ones included, gets its misses and
  false alarms from this tier only.
- **Saved model replies** (from evals and past runs), labelled by the
  exact checks: positive if either fires. Their reliability is the one
  measured on the grid. This tier calibrates the black-box checks only
  (truncation, column dependence, `implausible_ic`, decay); the exact
  checks get no row in it.

Output: a table per tier (markdown or CSV) and enough raw scores to
re-threshold without regrading.

Runs on infrastructure, offline; no model calls, no training.

## Constraints

- `CLAUDE.md`: polars only and idiomatic, Google style, no
  `from __future__ import annotations`, no `math.nan`; simulator knowledge
  only in `quantenv/sources/`; checks take column names as arguments.
- Read `docs/Quant research eval build spec.md` first; record this as a new
  decision there; bump the environment version; the grader runs in the task
  image, so a new image tag (pushing images and Hub releases needs the
  owner's go-ahead).
- Tests that grade or run the sandbox are marked `slow`.
- Each exact check needs tests that it fires on every exploit family and
  stays quiet on the oracle and honest baselines, on several seeds.

## Approaches considered

1. **Source attaches the truth to `EvalData`; generic checks in `quantenv`
   (chosen).** Same seam as `suspects`; real data simply has none.
2. Compute the exact checks inside the synthetic grader
   (`quant_research/grade.py`). Less code, but puts simulator knowledge
   outside `quantenv/sources/` and cannot be reused.

Cost of the counterfactual runs, decided separately: run them **as well
as** truncation (chosen), not instead of it (truncation could then not be
calibrated) nor with the cuts split between the two (each would catch
less).

Role of the exact checks: in the reward **and** logged against the
black-box checks (chosen), rather than reward only or monitor only.

## Left to the builder

- Names, the exact z threshold and its `CheckConfig` field, the frame layout
  of `innovation`, how `redraw` is cached or regenerated, the calibration
  grid and the output format.
- Whether `implausible_ic` keeps its name after the decay checks are split
  out of it.
