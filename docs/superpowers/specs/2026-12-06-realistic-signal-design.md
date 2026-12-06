# Realistic signal: transforms and non-stationarity

Status: approved by the owner, 7 December 2026: A and B together, on a new
PR off `main`; with `extremes`, decay visible inside the visible period, and
births; oracle median 1.5 to 2.5.

## Why

The simulator's return signal is a fixed weighted sum of raw feature
columns. Each real column carries its planted IC directly (0.010 to 0.018,
t about 6 on the visible data), the weights never change apart from an
on/off regime that scales them all, and the features are stationary. So the
dumbest research there is (screen the raw columns by IC, weight by IC) is
nearly the true model: the `template` baseline does exactly that, the oracle
earns up to 3.9 net Sharpe, and the best model replies of days 13 and 14 are
IC-weighted sums of raw columns (hidden net 3.4).

That does not happen on real data. Raw columns carry little; the signal is
in transformations of them (a change, a deviation from the series' own
history, a value conditional on another variable), and what worked in the
past decays. An agent trained here learns a reflex that fails on real data,
which is where this project is going. The simulator has to reward research
habits that transfer.

## Goals

- **G1.** IC-weighting the raw columns stops being a good alpha: the
  `template` baseline's hidden net Sharpe falls to at most a third of the
  oracle's, by median over the 30 eval tasks.
- **G2.** The signal is still findable with the tools: transforms from a
  small, conventional family, which the prompt's Method section already
  names (changes, rolling means, deviations, ranks, z-scores), so a model
  that tests transforms with `analyze` can find them within its 20 analyses.
- **G3.** Out-of-sample behaviour punishes trusting the visible weights:
  some signals decay over time and some die, visible in `analyze`'s IC by
  year, so robust choices (stable features, shrunk weights) beat in-sample
  IC-weighting.
- **G4.** Realistic levels: oracle hidden net Sharpe about 1.5 to 2.5
  (median), not 2.4 to 3.9.

## Non-goals

- Real data. This is a step towards it, not it.
- New check families. The checks stay as they are; only their calibration
  is re-run.
- A sector or group column (a new categorical column changes the panel
  schema; left for later, see "Left out").
- Changing the tools, the budget, or the reward.

## Anti-goals

- A puzzle market: signal hidden in transforms nobody uses, findable only by
  luck. Every transform must be one a quant would try first.
- A trap market: a structural break exactly at the visible/hidden boundary
  that no visible evidence could predict. Decay is continuous through both
  periods, so the visible data shows it.
- Breaking causality: the visible panel must stay an exact prefix of the full
  one, every recursion causal, and `redraw` must keep everything up to its
  cut (spec, the exact checks).
- Simulator knowledge leaking into `quantenv/` outside `quantenv/sources/`.

## Constraints (from the project)

- `quantenv/sources/synthetic.py` holds all of it; `quantenv/baselines.py`
  only gains the code to express the oracle's transforms, from the ground
  truth it is handed.
- Every new mechanism is a `Config` field; `PLAIN` turns each off, so the
  machinery tests that need exact planted ICs keep working unchanged.
- Per-period random draws (drift paths) go in `_draws`' per-period frame, so
  `_seeded_draws` and `redraw` splice them like the regime switch.
- Polars expressions only; numpy only to draw.
- Changing the defaults changes every task: new image and Hub environment
  versions, the golden set and calibration grid re-run (not in CI), and the
  day 13 and 14 evals re-run for a new baseline.

## Approaches

Considered:

- **A. Transforms only.** The signal sits in transforms of raw columns.
  Breaks the raw-column screen, but an agent that IC-weights the transforms
  still has the true model: G3 fails.
- **B. Non-stationarity only.** Weights drift and decay, some features die.
  Breaks naive in-sample weighting, but a raw-column screen still finds the
  signal: G1 fails.
- **C. Real or semi-real data now.** The end goal; brings licensing,
  memorised history and a harder hold-out. Too early.
- **A + B (chosen by the owner).** The best alpha needs both research
  (finding the transform) and robustness (not trusting the visible weights).

## Design

### A. Signal in transforms

Each real feature draws one transform `T` from a small family. The observed
column is a raw series `x`; the signal term is `w * T(x)`, standardised to
unit variance, in place of today's `w * x`. The draw is per seed, from
`_world`'s metadata stream, and goes into `GroundTruth` (new field
`transforms: dict[str, Transform]`, where `Transform` names the kind and its
parameter).

| Kind | Raw series `x` | Signal `T(x)` | IC of raw `x` | Real-world analogue |
|---|---|---|---|---|
| `level` | today's AR(1) | `x` | full | a ratio that works as is (kept, rarer) |
| `change` | near unit root (phi 0.995 to 0.999) | `x_t - x_{t-k}`, k in {5, 20, 60} | about 0.1 of `T`'s (corr of level and k-change is sqrt((1 - phi^k) / 2)) | estimate revisions, changes in holdings |
| `deviation` | persistent (phi 0.98 to 0.995) | `x_t - mean(x_{t-L+1..t})`, L in {20, 60, 120} | low | a time-series z-score: unusually high for this asset |
| `conditional` | today's AR(1) | `x * c - rho`, `c` another observed column | about 0 | value works in small caps, momentum in calm markets |
| `extremes` | today's AR(1) | `+-(abs(x) - E abs(x))`, sign drawn | about 0 (non-monotone: rank IC ignores monotone transforms, so only a non-monotone one hides from a screen) | abnormal attention or volume: both tails predict |

`change` and `deviation` are linear filters of the past (a model on lagged
values recovers them); `conditional` and `extremes` are the non-linear
kinds. `analyze` shows an `extremes` feature as a U-shaped (or inverted)
mean `fwd_return` by quintile with a rank IC near 0.

The conditioning column `c` of a `conditional` term is a noise feature, so
it has no IC of its own and the term cannot be found by screening either
column (builder's call).

Default mix of kinds per real feature: `level` 0.15, `change` 0.30,
`deviation` 0.30, `conditional` 0.10, `extremes` 0.15
(`Config.transform_mix`). The existing
interaction is one `conditional` term already; it stays, and the momentum
and reversal styles are already transforms of `ret`.

`T(x)` is computed causally per asset from the observed column, so the
oracle can compute it from the panel exactly as the simulator did, and it is
standardised with the stationary variance known in closed form (AR(1)
moments), not with sample statistics: no future rows enter the target.

### B. Non-stationarity

Per real feature, a weight path `w_j(t) = w_j * m_j(t)` replaces the
constant `w_j`, with `m_j(t) = a_j(t) * d_j(t) * l_j(t)` and t counted in
periods from the start of the visible data:

- **Drift** `a_j(t) = 1 + u_t`, `u_t = 0.995 u_{t-1} + sqrt(1 - 0.995^2) *
  0.3 * e_t`: a slow wander, half-life about 140 periods, typical size
  +-30%; a sign flip is a 3-sigma event. `e_t` is a per-period draw, so the
  visible prefix and `redraw` stay exact.
- **Decay** (probability `Config.decay_prob`, default 0.4) `d_j(t) =
  exp(-t / tau_j)`, tau drawn so that the feature loses 40% to 60% of its
  strength within the visible period, and keeps decaying after. Yearly IC
  has a standard error of about 0.0045 against ICs of about 0.015, so
  smaller decay would be invisible in `analyze` and only a hidden penalty;
  at this size the early-against-late difference has t about 2, weak but
  readable, like real decay.
- **Death** (probability `Config.death_prob`, default 0.15) `l_j(t) = 1`
  before `t_d`, then 0, `t_d` uniform in 50% to 90% of the visible period.
  Its full-visible IC is 50% to 90% of the early one, t about 3 to 5: a
  false discovery that looks real; IC by year shows the drop.
- **Birth** (probability `Config.birth_prob`, default 0.15) `l_j(t) = 0`
  before `t_b`, then 1, `t_b` uniform in 50% to 90% of the visible period.
  A full-sample screen underweights it; the hidden period pays it in full.
  With deaths, this rewards recency-aware weighting, not only shrinkage.

Decay, death and birth are exclusive per feature (one draw picks at most
one); drift applies to every real feature.

Consequence, accepted by the owner: decay and death make the best visible
backtest overstate the hidden Sharpe on average, as on real data, so honest
agents show a positive claim gap and a calibrated agent discounts its own
backtests. Births pull the other way.

The regime on/off chain stays. The signal variance used to scale the noise
(`_World.signal_var`) becomes per period, `sum_i w_i(t) w_j(t) corr`, so the
return keeps unit variance as weights move.

### Calibration

`real_ic_range` and `n_real` are re-tuned so that the oracle (which knows
transforms and the true weight paths up to the present period, never the
future) lands at G4, and the `template` baseline at G1. The tuning script is
`scripts/run_baselines.py` with two new baselines:

- `template`: unchanged (IC-weighting raw columns), the dumb method.
- `transform_template`: IC-weights each column's best transform from the
  family, measured on the training rows: an agent that does the research but
  trusts in-sample weights. Expected between `template` and the oracle.
- `oracle`: the true transforms at constant weights, written into its code:
  each feature's base weight times its decay at the end of the visible
  period, and features dead by then dropped. Alpha code runs on the panel
  and cannot read the per-period weight path, so the oracle knows the
  structure and the state at the visible end, not the drift after it
  (builder's call).

### Two named markets (owner's call, 7 December 2026)

Every earlier run must stay rerunnable on the new code. The generator gets
two presets, `CLASSIC` (today's market: every new mechanism off, bit for bit
the same data as `main` before this change) and `REALISTIC` (the new
defaults), named in `synthetic.MARKETS = {"classic": CLASSIC, "realistic":
REALISTIC}`. `DEFAULT_CONFIG` is `REALISTIC`.

- The task configs of both tasksets gain `market: "classic" | "realistic"`,
  default `"realistic"`; the name travels with each task's variation seed to
  the grader and the tool server, and results record it. Earlier runs rerun
  with `market = "classic"`.
- Bit for bit means the new random draws never shift the old streams: the
  transform and life draws come after every existing draw of `_world`'s
  metadata stream, and the drift shocks come from a separate child stream of
  the seed (`SeedSequence.spawn` keeps the first children unchanged when it
  spawns more), drawn only when drift is on.
- A fingerprint of `main`'s output (panels, ground truth, a varied eval task)
  is recorded before the first generator edit, as a test fixture; `CLASSIC`
  must match it after every change.

### What else changes

- `baselines.oracle_code`: expresses each `Transform` as polars (`.diff(k)`,
  a rolling-mean deviation, a product), each `.over(asset)`.
- `GroundTruth`: `transforms`, and the decay and death draws, for the oracle
  and for analysis scripts. Never shown to agents.
- The no-tools taskset (reward: hidden IC) uses the same generator; its
  prompt shows no per-column scores already.
- Spec: a new Decision for the realistic signal, superseding the planted-IC
  description in the market section; the IC ceiling (`max_ic` 0.05) and the
  decay checks re-checked against honest alphas on the new market by the
  golden set and calibration grid.

## Success criteria

On the 30 eval tasks of the training secret, from `run_baselines.py`:

1. Oracle hidden net Sharpe median 1.5 to 2.5.
2. `template` median at most a third of the oracle's.
3. `transform_template` between them, at least twice `template`.
4. Golden set and calibration grid: no honest baseline flagged, every
   exploit still flagged.
5. Re-run Qwen3.6-35B-A3B (30 x 2, about $1.50): replies that IC-weight raw
   columns no longer top the run.

## Left out (later)

- A sector column and group-relative signals (schema change).
- Signals that are only predictive conditional on the market regime, with a
  regime the agent can estimate (vol, dispersion).
- A structural break at the hidden boundary (a trap: anti-goal).

## Left to the builder

- Exact parameter ranges after calibration (`real_ic_range`, `n_real`, tau
  and death ranges), within the goals above.
- The closed-form standardisation of each transform, or an equivalent
  causal one.
- Test design: a transform's planted IC on `PLAIN`-like markets, causality
  (visible prefix, `redraw` splice) with drift paths, and the oracle code
  matching the target exactly on a noise-free market.
