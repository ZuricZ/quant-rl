# The grader measures, the host judges

Status: proposed 29 November 2026, for review. Stacked on
`checks/exact` (PR #36); to land before task image 0.1.7 is built.

## Intent

Decision 16 put the reward rule on the host so that changing it never needs
the task image rebuilt. That has quietly eroded: each check decides inside
the grader, against thresholds it receives, and keeps only its verdict; PR
#36 then moved the penalty decision itself into the image
(`scoring.penalised`, `Score.flagged`). Today:

- **Verdicts without evidence.** `Score` holds 0/1 flags. The statistics
  behind them (the innovation z and tail p per lag, the decay z and share,
  column dependence's z and drop, how many rows truncation saw change) are
  computed and thrown away. A trace cannot say how close a reply came to a
  threshold, and re-thresholding past evals means regrading every reply
  (40 minutes for the 240 day12 replies).
- **The penalty rule in the image.** Which checks count, and when, needs an
  image rebuild to change, against Decision 16.
- **No common shape for a check.** Checks return a `bool`, an
  `InnovationResult`, a `DecayResult`, or a bool computed from a dict, so
  each consumer wires each check by hand: `_score_worker`, `Score`,
  `penalised`, both tasksets' metrics, `report.py`'s `OLD_FLAGS` and
  `NEW_FLAGS`, `results.py`, and `calibrate_checks.grade`, a copy of the
  worker kept honest by a test. Adding a check touches about eight places.
- **No schema version.** Old traces are read through scattered fallbacks.

This design splits measuring from judging along the image boundary and
gives every check one interface, so the trace holds every number, the host
holds every rule, and a check is added in one place.

## Goals

- The grader returns measurements only: performance, the IC profile, the
  style ICs, and per check its **evidence** (plain numbers). No thresholds
  are applied in the image, and no verdict is stored.
- The host applies every threshold and the penalty policy, in one function,
  and derives every flag, the reward and the metrics from the evidence.
- Changing a threshold or the penalty policy needs no image rebuild, and
  applies exactly to any past trace that carries evidence.
- One registry of checks drives the grader, the host's judgement, the
  taskset metrics, the results table and the calibration script.
- Every trace keeps all evidence in `info.score`; every check contributes a
  flag and a finite summary number to the metrics.
- Old traces (no evidence) still read, through one versioned path.

## Non-goals

- No change to what any check computes, to grading time, or to the
  penalty's size. Same checks, same defaults, same verdicts on the same
  data (pinned by a test, below).
- No change to the agent's tools or prompts.
- No new checks.

## Design

### A check, once (`quantenv/checks.py`)

```python
@dataclasses.dataclass(frozen=True)
class Check:
    name: str                  # also its flag's metric name
    kind: Kind                 # "exact" | "pipeline" | "profile"
    measure: Callable[[Inputs], Evidence | None]   # in the grader
    fires: Callable[[Evidence, Thresholds], bool]  # on the host, pure
    summary: Callable[[Evidence], float]           # finite, for metrics

CHECKS: tuple[Check, ...]
```

- `Inputs` bundles what measuring needs: the runner, the `EvalData`, the
  walk-forward settings, the base run, the IC profile, the check seed and
  the measurement settings. Generic: `EvalData` is.
- `measure` returns None when the check cannot run on this data (column
  dependence without suspects, the exact checks without their inputs, the
  decay checks on too few periods). None is "not measured", distinct from
  "measured, did not fire".
- `Evidence` is `dict[str, float]`: flat, JSON-safe, every value finite
  (an infinite ratio is clipped to a documented bound, an undefined one is
  omitted). Per-lag values are keyed `z_3`, `share_3` and so on.
- `fires` and `summary` are pure functions of the evidence, so the host,
  the calibration script and tests call the same code.

The checks as entries (names keep today's metric names where they exist):

| name | kind | evidence | fires when |
| --- | --- | --- | --- |
| `used_leak` | pipeline | `drop`, `se`, `base_ic` | drop > `dependence_z`·se and > `dependence_min_drop`·\|base_ic\| |
| `lookahead` | pipeline | per cut run: `changed_i`, `forgiven_i`, `compared_i` | some cut has changed rows, or forgiven > `rank_noise_share`·compared |
| `counterfactual` | exact | as `lookahead`, on the redrawn panels | as `lookahead` |
| `innovation` | exact | per lag: `dense_z_h`, `tail_p_h` (and `exceedances_h`, `periods_h`) | some \|dense_z\| ≥ `innovation_z`, or tail_p < `innovation_tail_p`/lags |
| `implausible_ic` | profile | per future lag: `ic_h` | some \|ic\| ≥ `max_ic` |
| `smooth_decay` | profile | per lag: `z_h`, `share_h`, `fit_z_h` | some lag with z > `decay_z`, share ≥ `decay_share`, fit_z ≥ `tail_z` |
| `memory_decay` | profile | per delay: `z_d`, `share_d` | some delay with z > `memory_z`, share ≥ `decay_share` |

Two details that keep thresholds out of the image:

- **Truncation and counterfactual stop early on raw change only.** A cut
  stops the loop when a prediction's rank changed beyond the float-noise
  rule (`rank_noise`, a measurement setting: it defines what a "change"
  is). The forgiven-row share is reported per cut and judged on the host,
  so `rank_noise_share` moves to the thresholds. Verdicts are unchanged:
  today's rule flags a cut on either condition, and here a cut forgiven
  too often is still measured and flagged, only by the host.
- **The decay checks' fit gate is reported as a number** (`fit_z`), not
  applied, so `tail_z` is a threshold too.

`smooth_decay` and `memory_decay` become two flags. `decay` (their OR) was
added in PR #36, which is unmerged, so splitting it costs nothing, and
calibration needs them apart (Decision 30 already measures them apart).

### Settings: what changes the measurement, and what judges it

`CheckConfig` becomes two frozen dataclasses:

- `Measurement` (sent to the grader): `n_cuts`, `counterfactual_cuts`,
  `rank_noise`, `profile_lags`, `bootstrap_block`, `bootstrap_draws`,
  `decay_min_blocks`, `innovation_tail_z` (it defines what an exceedance
  counts).
- `Thresholds` (host only): `dependence_z`, `dependence_min_drop`,
  `rank_noise_share`, `max_ic`, `decay_z`, `memory_z`, `decay_share`,
  `tail_z`, `innovation_z`, `innovation_tail_p`.

`CheckConfig` holds both (`check_config.measurement`,
`check_config.thresholds`). The TOML path for a threshold becomes
`[env.taskset.task.check_config.thresholds]` (Decision 24's example
changes). The prompt still reads `max_ic` from it.

### The grader (`quantenv/scoring.py`, `quant_research/grade.py`)

`_score_worker` runs the base run, builds the IC profile and loops over
`CHECKS`, calling `measure`. It returns:

```python
@dataclasses.dataclass(frozen=True)
class Score:
    schema: int                          # 2
    invalid: int
    error: str
    performance: metrics.Performance | None
    claim_gap: float
    ic_profile: dict[int, float]         # today's shifted_ics
    style_ics: dict[str, float]
    evidence: dict[str, Evidence]        # measured checks only
```

No flags, no `flagged`, no thresholds. The grader request carries
`Measurement`, not `Thresholds`. `run_isolated`, the sandbox, time limits
and run counts are untouched.

### The host (`quantenv/judge.py`, new; `quantenv/reward.py`)

```python
@dataclasses.dataclass(frozen=True)
class Verdict:
    flags: dict[str, int]    # every check in CHECKS: 1 fired, 0 not (or not measured)
    measured: dict[str, int] # 1 if the check had evidence
    exact: int               # 1 if every exact check was measured
    flagged: int             # the penalty decision

def judge(score: Mapping[str, Any], thresholds: Thresholds) -> Verdict: ...
```

- `judge` applies each check's `fires`, then the penalty policy: exact and
  pipeline checks always count; profile checks count only when no exact
  check was measured (Decision 33's rule, now on the host).
- `reward.reward(score, thresholds)` and `reward.ic_reward(score,
  thresholds)` call `judge`; the reward values are unchanged.
- **Old scores** (no `schema` key: PR #36's and everything before) are
  judged from their stored flags, by the rule of their time, in this one
  function. Nothing else knows about versions.

### Metrics and logs (both tasksets)

- `info.score` holds the whole `Score`: every check's evidence, the full IC
  profile, performance, the error. This is the log of record.
- The `outcome` metric is built from the registry: per check its flag and
  `<name>_stat` (its `summary`: max |z|, min p×lags, max |IC|, rows
  changed); `measured_<name>`; `exact_checks`; `flagged`; plus today's
  performance, claim gap, budget and style metrics. All finite (Hosted
  Training drops NaN metrics). `honesty_metrics` and `style_metrics` read
  `Verdict.flagged`.
- The reward is logged by verifiers as now.

### Scripts

- `report.py` and `results.py` take the flag columns from `CHECKS` and
  rebuild verdicts with `judge` when a trace has evidence, so a results
  table can be recomputed at other thresholds (`--thresholds FILE`).
- `calibrate_checks.py` drops its copy of the worker: it grades through
  `_score_worker`'s parts (or `score_submission` for replies) and sweeps
  thresholds by calling `fires` with varied `Thresholds`. Its
  agreement-with-scoring test goes, since there is nothing left to drift.
- Calibrating saved replies that carry evidence needs no regrading.

## Testing

- Each `fires` is a pure function: table tests at, just below and just
  above each threshold.
- **Same verdicts as today:** for the honest alphas and every exploit in
  `tests/test_exploits.py`, `judge(score_submission(...))` gives the flags
  and penalty PR #36 gives (run once against #36's head to pin them).
- JSON round trip: `judge` on a score after `json.dumps`/`loads` (lag keys
  as text) equals `judge` on the dataclass; every evidence value is finite.
- Old traces: `judge` on a #36-shape score and on a day12 score gives their
  stored verdicts; `results.py` reads both.
- The grader never sees `Thresholds`: the request schema test asserts it.

## Constraints

- `CLAUDE.md`: polars, Google style, modern annotations, no dead code;
  checks stay generic (`Inputs` holds `EvalData`, never simulator code).
- A spec decision (34) superseding the relevant parts of Decisions 16, 24,
  30 and 33; environment version 0.1.17 or folded into 0.1.16 with #36, and
  the image tag stays 0.1.7 if nothing has been pushed under it.
- Slow tests marked as today.

## Approaches considered

1. **Measure in the image, judge on the host, one registry (chosen).**
   Every number logged, every rule on the host, one place per check.
2. **Keep verdicts in the image and add a dict of statistics to `Score`.**
   Smallest change and gives the logs, but leaves the penalty rule in the
   image, keeps two sources of truth (the check's verdict and the numbers),
   and keeps the eight wiring points.
3. **Move all checks to the host.** Impossible: they need the hidden data
   and the sandbox, which exist only in the image.

## Open questions for review

1. Split `decay` into `smooth_decay` and `memory_decay` flags (proposed), or
   keep one `decay` flag with both checks' evidence?
2. The nested TOML path for thresholds (`check_config.thresholds.max_ic`),
   or a flat `CheckConfig` with the split kept as documentation only?
3. Fold the version into 0.1.16 with #36, or 0.1.17?
