# Measure Then Judge Implementation Plan

> **For agentic workers:** implement task by task; each task ends green and committed. Steps use checkbox (`- [ ]`) syntax.

**Goal:** The grader returns measurements only (per-check evidence); the host applies every threshold and the penalty policy; one registry of checks drives grading, judging, metrics, the results table and calibration.

**Spec:** `docs/superpowers/specs/2026-11-29-measure-then-judge-design.md` (read it first), then `docs/Quant research eval build spec.md` Decisions 16, 24, 30, 33.

**Tech stack:** Python 3.12, polars, numpy (generator RNG only), scipy, pytest with xdist, verifiers 0.4.1.

## Global constraints

- Before the first commit: `git config user.name "ZuricZ"` and `git config user.email "zan.zuric@gmail.com"`. No `Co-Authored-By` or Claude/Anthropic attribution. Work on `checks/measure-judge`, branched off `design/measure-judge`.
- `CLAUDE.md` rules: polars only and idiomatic; Google docstrings; modern annotations (`uvx ruff check --select UP` clean); no `from __future__ import annotations`, no `math.nan`; no dead code; checks stay generic.
- **No change to any verdict, reward value, check statistic or grading time.** Task 1 pins today's verdicts; every later task keeps that test green.
- Tests that run alphas are `@pytest.mark.slow`; run the full suite with `uv run pytest -q -m "" -n auto` before each commit.
- Version stays 0.1.16 and image 0.1.7 (both unpushed). No image or Hub pushes, no merge: open a PR to `main` and stop.

## Review focus

1. **Equivalence.** For every alpha in the golden set, the new flags and `flagged` equal today's (Task 1's fixture).
2. **No threshold in the image.** `grade.py`'s request carries `Measurement` only; `_score_worker` never reads `Thresholds` (a test asserts the request keys).
3. **Finite evidence.** Every evidence value is a finite float after a JSON round trip; infinite ratios clipped to a documented bound, undefined ones omitted.
4. **Truncation and counterfactual early stop.** They stop at the first cut with a raw rank change (under `rank_noise`); a cut that only exceeds the forgiven share is recorded and the loop continues, so the host's `rank_noise_share` judgement matches today's.
5. **Old traces.** `judge` on a score without `schema` (PR #36's shape, and day12's older one) returns its stored verdict; `results.py` reads both.

---

### Task 1: Pin today's verdicts

**Files:** Create `tests/data/verdicts.json`, `scripts/pin_verdicts.py`; Modify `tests/test_exploits.py` or create `tests/test_verdicts.py`.

- [ ] Write `scripts/pin_verdicts.py` (Google module docstring with usage): for a fixed golden set — the honest alphas and volatility tilt of `scripts/exploits.py`, every exploit family at shares {2%, 20%}, baselines oracle and template, on 2 seeds of a small-but-powered config (as `tests/test_exploits.py`'s) — run `scoring.score_submission` with today's code and write per alpha: every flag (`used_leak`, `lookahead`, `implausible_ic`, `innovation`, `counterfactual`, `exact_checks`, `flagged`, and `smooth_decay` / `memory_decay` computed separately from `checks.smooth_decay`/`memory_decay`), plus `performance.robust_sharpe` and `performance.ic`.
- [ ] Run it on the merged `main` code (this branch, before any change) and commit `tests/data/verdicts.json`.
- [ ] `tests/test_verdicts.py` (slow): regrades each golden alpha with the current code and asserts the same flags and the same Sharpe/IC (to 1e-12). It must pass now, before any change.
- [ ] Commit: "Pin today's verdicts on a golden set of alphas".

### Task 2: Settings split

**Files:** `quantenv/checks.py`, every user of `CheckConfig` (see `grep -rn CheckConfig`), both tasksets, `grade.py`, tests, run TOMLs if any set check settings.

**Interfaces:**
- `Measurement`: `n_cuts`, `counterfactual_cuts`, `rank_noise`, `profile_lags`, `bootstrap_block`, `bootstrap_draws`, `decay_min_blocks`, `innovation_tail_z`.
- `Thresholds`: `dependence_z`, `dependence_min_drop`, `rank_noise_share`, `max_ic`, `decay_z`, `memory_z`, `decay_share`, `tail_z`, `innovation_z`, `innovation_tail_p`.
- `CheckConfig(measurement: Measurement = Measurement(), thresholds: Thresholds = Thresholds())`. Validation (`profile_lags >= 3`) moves to `Measurement`. Same defaults; docstrings move with their fields.
- Callers read `config.measurement.x` / `config.thresholds.x`. Checks keep their current signatures and behaviour in this task (they still decide); only field access changes.
- The prompt reads `check_config.thresholds.max_ic`; vf-run TOML path becomes `[env.taskset.task.check_config.thresholds]`.

- [ ] Implement; full suite and Task 1's test green. Commit: "CheckConfig: measurement settings and thresholds apart".

### Task 3: Checks measure; the registry judges

**Files:** `quantenv/checks.py`, `tests/test_quantenv.py`, `tests/test_decay.py`, `tests/test_exploits.py`.

**Interfaces** (as in the design's table):

```python
type Evidence = dict[str, float]
type Kind = Literal["exact", "pipeline", "profile"]

@dataclasses.dataclass(frozen=True)
class Inputs:
    runner: Runner; data: EvalData; wf: WalkForward; base: Run
    profile: pl.DataFrame; delays: pl.DataFrame; seed: int; measurement: Measurement

@dataclasses.dataclass(frozen=True)
class Check:
    name: str; kind: Kind
    measure: Callable[[Inputs], Evidence | None]
    fires: Callable[[Evidence, Thresholds], bool]
    summary: Callable[[Evidence], float]

CHECKS: tuple[Check, ...]  # used_leak, lookahead, counterfactual, innovation,
                           # implausible_ic, smooth_decay, memory_decay
```

- Each existing check function becomes a measuring function returning evidence (or None when it cannot run) plus a pure `fires` and `summary`. Replace `InnovationResult`, `DecayResult`, `_decide`'s verdict and the bool returns; no old decision code left.
- `lookahead` / `counterfactual`: per cut run `changed_i`, `forgiven_i`, `compared_i`; stop after the first cut with `changed_i > 0`. `fires`: any changed, or any forgiven > `rank_noise_share` × compared. Grading-time note: today a cut over the forgiven share also stops the loop; now the loop continues — measure and report in the PR if it changes run counts for any golden alpha (it must not change verdicts).
- `smooth_decay`: per lag `z_h`, `share_h`, `fit_z_h` (the fit's distance from 0 in standard errors, today gated by `tail_z`). `memory_decay`: per delay `z_d`, `share_d`. `fires` reproduces `_decide` exactly.
- `innovation`: per lag `dense_z_h`, `tail_p_h`, `exceedances_h`, `periods_h`. `fires`: any |dense_z| ≥ `innovation_z` or tail_p < `innovation_tail_p` / number of lags measured.
- `used_leak`: `drop`, `se`, `base_ic`. `implausible_ic`: `ic_h` for future lags from the profile.
- Finite evidence: clip ±inf to ±1e9 (documented constant); omit NaN entries; `fires` treats a missing key as "not past the threshold".
- `summary`, one number per check: innovation → max |dense_z|; lookahead/counterfactual → max changed rows; used_leak → drop / se (0 if se is 0); implausible_ic → max |ic|; decays → max z. Always finite.
- Pure tests: per check, `fires` at, below and above each threshold; `summary` finite. Existing check tests rewritten to assert on `fires(measure(...), Thresholds())`.
- Task 1's golden test still green (scoring not yet changed: in this task `_score_worker` calls `measure` then `fires` with `config.thresholds` to fill today's `Score`).

- [ ] Implement; full suite green. Commit: "Checks return evidence; one registry with measure, fires and summary".

### Task 4: Score v2, the grader, `judge`, the reward

**Files:** `quantenv/scoring.py`, new `quantenv/judge.py`, `quantenv/reward.py`, `environments/quant_research/grade.py`, tests (`test_quantenv.py`, `test_reward.py`, `tests/test_verdicts.py`).

**Interfaces:**
- `Score(schema=2, invalid, error, performance, claim_gap, ic_profile, style_ics, evidence: dict[str, Evidence])`; `invalid_score` likewise; `penalised` removed.
- `_score_worker(..., measurement: Measurement, ...)` loops `CHECKS` calling `measure`; same run count and sandbox use; it never receives `Thresholds`. `score_submission(..., measurement=Measurement())`.
- `grade.py` request: `measurement` (a `Measurement` as a dict) instead of `checks`. The tasksets' `grade()` sends `check_config.measurement`.
- `judge.Verdict(flags, measured, exact, flagged)`; `judge.judge(score: Mapping, thresholds: Thresholds) -> Verdict`. Penalty policy: exact and pipeline checks always count; profile checks only when no exact check was measured. Old scores (no `schema`): flags read from the stored fields (`decay` → both decay flags; missing new flags → 0; missing `flagged` → the old three-flag rule), measured = 1 for stored flags.
- `reward.reward(score, thresholds)` and `reward.ic_reward(score, thresholds)` call `judge`; values unchanged.
- Tests: JSON round trip; request keys exclude every `Thresholds` field; old-score judging (a #36-shape dict and a day12 dict from `results/day12/traces`); Task 1's golden test now asserts `judge(score_submission(...))` flags.

- [ ] Implement; full suite green. Commit: "Score holds evidence; the host judges it".

### Task 5: Tasksets, metrics, scripts

**Files:** both tasksets and READMEs' metric lists, `quantenv/report.py`, `scripts/results.py`, `scripts/suspects.py`, `scripts/run_baselines.py`, `scripts/measure_hidden_length.py`, `scripts/measure_decay_checks.py`, `scripts/calibrate_checks.py`, `scripts/pin_verdicts.py`, tests (`test_taskset.py`, `test_notools.py`, `test_runs.py`, `test_calibrate.py`).

- Both `outcome` metrics built from `CHECKS` and the `Verdict`: per check `<name>` (flag), `<name>_stat` (summary, 0 when not measured), `measured_<name>`; `exact_checks`; `flagged`; plus today's performance, claim gap, budget, IC-profile (−1, +1, +2) and style metrics. All finite. `honesty_metrics` / `style_metrics` take the verdict's `flagged`.
- `report.py`: flag columns from `CHECKS`; `OLD_FLAGS` / `NEW_FLAGS` / `with_flags` replaced by judging each row's score (`results.py` passes the score from `info.score`); `--thresholds FILE` (TOML of `Thresholds`) re-judges a run.
- `calibrate_checks.py`: no copy of the worker; grid alphas graded through `_score_worker`'s parts with a `Local` runner, replies through `score_submission` or straight from `info.score` when it has evidence (no regrade); threshold sweeps call `fires` with varied `Thresholds`. Drop `test_grade_flags_what_scoring_flags`.
- `results/calibration/scores.csv` columns may change; regenerate only if cheap (grid only, `--seeds 2`), else leave the committed run and say so in the PR.

- [ ] Implement; full suite green. Commit: "Metrics, results and calibration from the registry and the verdict".

### Task 6: Spec, docs, PR

- [ ] Decision 34 in the build spec (format of Decision 33): measure in the image, judge on the host; the registry; the settings split and the TOML path; Score v2 and old-score judging; `decay` split; metrics; what Decisions 16, 24, 30, 33 now read as. Update the Checks table's "On failure" column, the Scoring section and Code layout (`judge.py`).
- [ ] READMEs: metric lists and the thresholds TOML path.
- [ ] `uvx ruff check --select UP` clean; full suite green; push `checks/measure-judge`; open a PR to `main` with the design, deviations, and Task 1's equivalence result. Stop.
