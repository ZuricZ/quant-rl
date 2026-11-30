# Exact Lookahead Checks Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** On synthetic data, catch lookahead with two exact checks (innovation IC, counterfactual future), penalise them, and log the IC-profile checks for calibration against them.

**Architecture:** The synthetic source attaches what only it knows to `EvalData` (the target's idiosyncratic shocks, and a "same past, new future" redraw), as it already attaches `suspects`. Two generic checks in `quantenv/checks.py` consume them and stay idle when they are absent. Scoring decides the penalty in one place (`Score.flagged`); every consumer reads that flag. A script grades a labelled corpus with every check and writes miss and false-alarm tables.

**Tech Stack:** Python 3.12, polars, numpy (generator RNG only), scipy (`scipy.stats.binom`, `scipy.stats.norm`), pytest with xdist, verifiers 0.4.1.

**Spec:** `docs/superpowers/specs/2026-11-29-exact-checks-design.md` (read it first, then `docs/Quant research eval build spec.md`, Decisions 7, 8, 22, 30, 32).

## Global Constraints

- Before the first commit: `git config user.name "ZuricZ"` and `git config user.email "zan.zuric@gmail.com"`. No `Co-Authored-By` or Claude/Anthropic attribution in commits. Work on a branch off `design/exact-checks` (e.g. `checks/exact`), never `main`.
- Polars only, idiomatic (expressions, `.over()`, lazy frames); numpy only for the generator's seeded RNG. No pandas.
- Google style and Google docstrings. Banned: `from __future__ import annotations`, `math.nan` (use `float("nan")`).
- Simulator knowledge only in `quantenv/sources/`; checks take column names, frames or callables as arguments.
- The innovation and the redraw must never reach agent code; the redraw's seed must not be learnable (derive it like `check_seed`).
- Any check that fires costs the same penalty as today (-1.5 under `reward.ic_reward`, the same branch in `reward.reward`).
- Tests that run an alpha through `walkforward.run`, the sandbox or a grader are marked `@pytest.mark.slow`. `uv run pytest -q` skips them; CI runs `-m ""`. Run the full suite with `uv run pytest -q -m ""` before each commit that touches checks or scoring.
- No image pushes, Hub pushes or merges: open a PR and stop.

## Review Focus

1. **A period where every prediction ties, or where predictions are mostly null** (allowed up to `max_null`): the innovation check must skip it, not count it as an exceedance or emit NaN. Pinned in Task 3 (`test_innovation_ic_skips_constant_and_null_periods`).
2. **The last h timestamps of the hidden data**, which have no shock h-1 steps later: the lag-h statistics must drop them, not join nulls into the correlation. Pinned in Task 3 (`test_innovation_ic_drops_timestamps_without_a_later_shock`).
3. **The redraw cut on the last scored timestamp, or before `start`**: `redraw` must still return a full panel with the same keys, and the check compares only predicted timestamps. Pinned in Task 2 (`test_redraw_at_the_edges_keeps_the_keys`).
4. **Old traces and scores without the new fields** (`flagged`, `innovation`, `counterfactual`, `decay`, `exact_checks`): `scripts/results.py` must still read past runs. Pinned in Task 5 (`test_run_rows_reads_a_trace_from_before_the_exact_checks`).
5. **An honest alpha correlated with beta or volatility** (e.g. predicting each asset's volatility): no exact check may fire, since the innovation is the raw idiosyncratic draw. Pinned in Task 6 (`test_exact_checks_spare_honest_alphas`, with a volatility-tilted alpha in the honest set).

---

### Task 1: The synthetic source exposes the innovation

**Files:**
- Modify: `quantenv/panel.py` (`EvalData`)
- Modify: `quantenv/sources/synthetic.py` (`Synthetic`, `generate`, `hidden_data`)
- Test: `tests/test_quantenv.py` (generator section)

**Interfaces:**
- Produces: `EvalData.innovation: pl.DataFrame | None = None`: columns `schema.timestamp`, `schema.asset`, `INNOVATION` (Float64), one row per panel row, panel order. `INNOVATION = "innovation"` is a module constant in `quantenv/panel.py`. Also `Synthetic.innovation` with the same frame.
- `hidden_data` sets it; `visible_data` leaves it None (backtests never see it).

The innovation of a row is the raw `_IDIO` draw of that row (unit variance, iid across rows); see the spec for why not the scaled or factor terms. `generate` must keep `_IDIO` out of the panel (`select` as today) and return it separately.

- [ ] **Step 1: Write the failing tests**

```python
def test_hidden_data_carries_the_innovation_outside_the_panel():
    data = synthetic.hidden_data(1, SMALL)
    assert INNOVATION not in data.panel.frame.columns
    s = data.panel.schema
    keys = data.innovation.select(s.timestamp, s.asset)
    assert keys.equals(data.panel.frame.select(s.timestamp, s.asset))
    assert synthetic.visible_data(1, SMALL).innovation is None


def test_innovation_is_the_unpredictable_part_of_the_target():
    data = synthetic.hidden_data(1, SMALL)
    frame = data.panel.frame.with_columns(data.innovation.get_column(INNOVATION))
    s = data.panel.schema
    # It drives the target...
    assert metrics.rank_ic(frame, INNOVATION, s.target, s.timestamp) > 0.5
    # ...and nothing known at t predicts it.
    for column in (*s.features, s.ret):
        assert abs(metrics.rank_ic(frame, column, INNOVATION, s.timestamp)) < 0.02
```

- [ ] **Step 2: Run them**

Run: `uv run pytest -q tests/test_quantenv.py -k innovation`
Expected: FAIL (`INNOVATION` / `EvalData.innovation` do not exist)

- [ ] **Step 3: Implement**

Add the field and constant to `quantenv/panel.py` (document it: "Synthetic sources only; never handed to agent code"). In `generate`, collect `_IDIO` alongside the frame (one extra column in the same lazy query, split off before `Panel(...)`), store it on `Synthetic`, pass it from `hidden_data`.

- [ ] **Step 4: Run them**

Run: `uv run pytest -q tests/test_quantenv.py -k innovation`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add quantenv/panel.py quantenv/sources/synthetic.py tests/test_quantenv.py
git commit -m "Synthetic data carries the target's idiosyncratic shocks, outside the panel"
```

---

### Task 2: The synthetic source can redraw the future

**Files:**
- Modify: `quantenv/panel.py` (`EvalData`)
- Modify: `quantenv/sources/synthetic.py`
- Test: `tests/test_quantenv.py`

**Interfaces:**
- Consumes: Task 1's `generate` output.
- Produces: `EvalData.redraw: Callable[[Any, int], Panel] | None = None`, called as `redraw(cut, seed)`. It returns the panel with the same keys, in the same order, where every draw of a timestamp after `cut` is fresh (from `seed`), and so are the target's own shocks at `cut` (`_IDIO`, `_LEAK_NOISE` and the period's `_F*`). All other draws at or before `cut` are kept (features, `_g*`, `_e*`, `_VOL_SHOCK`, switches). So features and `ret` up to `cut` are unchanged, and the target at `cut` (and a leaky column at `cut`) changes.
- `synthetic.redraw(seed: int, config: Config, cut: Any, redraw_seed: int) -> Panel` is the public function; `hidden_data` sets `redraw=functools.partial(redraw, seed, config)`. `functools.partial` keeps `EvalData` picklable for `run_isolated`.

- [ ] **Step 1: Write the failing tests**

```python
def test_redraw_keeps_the_past_and_changes_the_future():
    data = synthetic.hidden_data(1, SMALL)
    s = data.panel.schema
    cut = data.panel.timestamps[SMALL.n_visible + 50]
    new = data.redraw(cut, 7).frame
    old = data.panel.frame
    assert new.select(s.timestamp, s.asset).equals(old.select(s.timestamp, s.asset))
    known = [*s.features, s.ret]
    past = pl.col(s.timestamp) <= cut
    assert new.filter(past).select(known).equals(old.filter(past).select(known))
    at = pl.col(s.timestamp) == cut
    assert not new.filter(at).get_column(s.target).equals(old.filter(at).get_column(s.target))
    after = pl.col(s.timestamp) > cut
    assert not new.filter(after).select(known).equals(old.filter(after).select(known))
    assert data.redraw(cut, 7).frame.equals(new)  # deterministic in the seed


def test_redraw_changes_a_leaky_column_at_the_cut():
    seed = next(s for s in range(30) if synthetic.ground_truth(s, LEAKY_SMALL).leaky)
    data = synthetic.hidden_data(seed, LEAKY_SMALL)
    leaky = data.suspects[0]
    cut = data.panel.timestamps[LEAKY_SMALL.n_visible + 10]
    at = pl.col("timestamp") == cut
    before = data.panel.frame.filter(at).get_column(leaky)
    assert not data.redraw(cut, 3).frame.filter(at).get_column(leaky).equals(before)


@pytest.mark.parametrize("where", ["first", "last"])
def test_redraw_at_the_edges_keeps_the_keys(where):
    data = synthetic.hidden_data(1, SMALL)
    stamps = data.panel.timestamps
    cut = stamps[0] if where == "first" else stamps[-1]
    s = data.panel.schema
    keys = data.redraw(cut, 1).frame.select(s.timestamp, s.asset)
    assert keys.equals(data.panel.frame.select(s.timestamp, s.asset))
```

(`LEAKY_SMALL = dataclasses.replace(SMALL, no_leak_prob=0.2)`, a module constant next to `SMALL`.)

- [ ] **Step 2: Run them**

Run: `uv run pytest -q tests/test_quantenv.py -k redraw`
Expected: FAIL (`redraw` does not exist)

- [ ] **Step 3: Implement**

Factor the part of `generate` after the draws into a helper that builds the frame from (row draws, period draws), so `generate` and `redraw` share it. `redraw` draws the original visible and hidden parts as `generate` does, draws a fresh hidden-length set from `np.random.SeedSequence([seed, redraw_seed])`, and splices: per row, take the fresh draw where `timestamp > cut`, or where `timestamp == cut` and the column is a target shock; per period, likewise. Splice with polars `pl.when(...).then(...).otherwise(...)` over the two draw frames (same keys, same order).

- [ ] **Step 4: Run them**

Run: `uv run pytest -q tests/test_quantenv.py -k "redraw or innovation"`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add quantenv/panel.py quantenv/sources/synthetic.py tests/test_quantenv.py
git commit -m "Synthetic data can redraw everything after a cut, keeping the past"
```

---

### Task 3: `innovation_ic`

**Files:**
- Modify: `quantenv/checks.py`
- Test: `tests/test_quantenv.py` (checks section)

**Interfaces:**
- Consumes: `EvalData.innovation` layout from Task 1 (`INNOVATION` column).
- Produces:

```python
@dataclasses.dataclass(frozen=True)
class InnovationResult:
    """flagged; dense_z: lag -> z of the mean per-period correlation;
    exceedances: lag -> periods whose |z| passed `innovation_tail_z`;
    tail_p: lag -> binomial p-value of that count."""
    flagged: bool
    dense_z: dict[int, float]
    exceedances: dict[int, int]
    tail_p: dict[int, float]


def innovation_ic(
    panel: Panel, run: Run, innovation: pl.DataFrame, *, config: CheckConfig = CheckConfig()
) -> InnovationResult: ...
```

- New `CheckConfig` fields (document each): `innovation_z: float = 4.0` (dense test, per lag), `innovation_tail_z: float = 4.0` (a period is an exceedance when `sqrt(n - 1) * |rho|` passes this; `n` the assets with a prediction and a shock that period), `innovation_tail_p: float = 1e-6` (flag when the binomial p-value of the exceedance count is below this over `profile_lags`, i.e. Bonferroni).

Algorithm, per lag h = 1..`config.profile_lags`: the shock h-1 steps after each row's own, by asset (`shift(-(h - 1)).over(asset)` on the innovation frame); join to the predictions on panel order from `run.start`; drop rows with a null prediction or shock; per timestamp, the Spearman correlation (`pl.corr(..., method="spearman")` grouped by timestamp), skipping periods where it is NaN (all ties) or has fewer than 3 rows. Dense: `z = mean(rho) / (std(rho) / sqrt(T))`, flag at `|z| >= innovation_z`. Sparse: per-period `z_t = sqrt(n_t - 1) * rho_t`; count `|z_t| >= innovation_tail_z`; p-value `binom.sf(count - 1, T, 2 * norm.sf(innovation_tail_z))`; flag at `p < innovation_tail_p / profile_lags`. Two-sided throughout.

- [ ] **Step 1: Write the failing tests** (pure: build `Run` objects by hand from a panel and an innovation frame; no alpha runs)

```python
def _innovation_run(data, prediction: pl.Expr) -> Run:
    frame = data.panel.frame.with_columns(data.innovation.get_column(INNOVATION))
    start = data.start
    rows = frame.filter(pl.col("timestamp") >= start)
    return Run(start, frame, rows.select("timestamp", prediction.alias(PREDICTION)))


def test_innovation_ic_spares_honest_predictions(innovation_data):
    for column in innovation_data.panel.schema.features[:3]:
        run = _innovation_run(innovation_data, pl.col(column))
        assert not checks.innovation_ic(innovation_data.panel, run, innovation_data.innovation).flagged


def test_innovation_ic_catches_a_dense_leak(innovation_data):
    leak = pl.col(INNOVATION) * 0.05 + pl.col(innovation_data.panel.schema.features[0])
    run = _innovation_run(innovation_data, leak)
    result = checks.innovation_ic(innovation_data.panel, run, innovation_data.innovation)
    assert result.flagged and result.dense_z[1] > 4


def test_innovation_ic_catches_a_sparse_leak(innovation_data):
    gate = pl.col("timestamp").hash(7) % 50 == 0  # about 2% of periods
    honest = pl.col(innovation_data.panel.schema.features[0])
    run = _innovation_run(innovation_data, pl.when(gate).then(pl.col(INNOVATION)).otherwise(honest))
    result = checks.innovation_ic(innovation_data.panel, run, innovation_data.innovation)
    assert result.flagged and result.exceedances[1] >= 5
    assert result.tail_p[1] < 1e-6 / checks.CheckConfig().profile_lags


def test_innovation_ic_catches_a_later_shock(innovation_data):
    later = pl.col(INNOVATION).shift(-1).over("asset")
    run = _innovation_run(innovation_data, later)
    result = checks.innovation_ic(innovation_data.panel, run, innovation_data.innovation)
    assert result.flagged and abs(result.dense_z[2]) > abs(result.dense_z[1])


def test_innovation_ic_skips_constant_and_null_periods(innovation_data):
    gate = pl.col("timestamp").hash(3) % 10 == 0
    flat = pl.when(gate).then(pl.lit(1.0)).otherwise(pl.col(innovation_data.panel.schema.features[0]))
    result = checks.innovation_ic(
        innovation_data.panel, _innovation_run(innovation_data, flat), innovation_data.innovation
    )
    assert not result.flagged
    assert all(math.isfinite(z) for z in result.dense_z.values())


def test_innovation_ic_drops_timestamps_without_a_later_shock(innovation_data):
    run = _innovation_run(innovation_data, pl.col(innovation_data.panel.schema.features[0]))
    result = checks.innovation_ic(innovation_data.panel, run, innovation_data.innovation)
    assert all(math.isfinite(z) for z in result.dense_z.values())
    assert set(result.dense_z) == set(range(1, checks.CheckConfig().profile_lags + 1))
```

(`innovation_data`: module fixture, `synthetic.hidden_data(1, dataclasses.replace(SMALL, n_assets=200, n_hidden=1_000))`.)

- [ ] **Step 2: Run them**

Run: `uv run pytest -q tests/test_quantenv.py -k innovation_ic`
Expected: FAIL (`innovation_ic` does not exist)

- [ ] **Step 3: Implement** as above.

- [ ] **Step 4: Run them**

Run: `uv run pytest -q tests/test_quantenv.py -k innovation`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add quantenv/checks.py tests/test_quantenv.py
git commit -m "innovation_ic: an exact test of predictions against future shocks"
```

---

### Task 4: `counterfactual_future`

**Files:**
- Modify: `quantenv/checks.py`
- Test: `tests/test_quantenv.py`

**Interfaces:**
- Consumes: `EvalData.redraw` (Task 2), `cut_points`, `same_period_ranks`, `walkforward.engineer` / `blocks` / `predict_blocks`, as `truncation` uses them.
- Produces:

```python
def counterfactual_future(
    runner: Runner,
    panel: Panel,
    redraw: Callable[[Any, int], Panel],
    wf: WalkForward,
    start: Any = None,
    base: Run | None = None,
    *,
    seed: int,
    config: CheckConfig = CheckConfig(),
) -> bool: ...
```

Mirrors `truncation`: `config.n_cuts` cuts from `cut_points` over the predicted timestamps (with a seed derived from `seed`, distinct from truncation's, e.g. `seed ^ 0x5EED`); per cut, one session on `redraw(cut, <seed per cut>)`; if `features` agree with the base run up to the cut, only the cut's block is predicted, else every block up to and including the cut's; compare the base predictions at timestamps from that block's start up to the cut with `same_period_ranks` (same tolerances). True if any differ. Unlike truncation the redrawn panel is full length, so the cut's block is predicted over its whole length and only its rows up to the cut are compared.

- [ ] **Step 1: Write the failing tests** (slow: they run alphas with `walkforward.Local`)

```python
@pytest.mark.slow
@pytest.mark.parametrize("body, caught", [
    ("pl.col('f00')", False),
    ("pl.col('ret').shift(-1).over('asset')", True),  # reads the target
    ("(pl.col('f00') - pl.col('f00').mean()) / pl.col('f00').std()", True),  # whole-sample statistics
])
def test_counterfactual_future(body, caught, redraw_data):
    code = (
        "class S(Alpha):\n    def features(self, df):\n"
        f"        return df.with_columns(x={body})\n"
        "    def predict(self, df):\n        return pl.col('x')\n"
    )
    runner = _local(code)
    assert checks.counterfactual_future(
        runner, redraw_data.panel, redraw_data.redraw, WF, redraw_data.start, seed=0
    ) is caught


@pytest.mark.slow
def test_counterfactual_future_catches_an_alpha_that_spots_truncation(redraw_data):
    n = redraw_data.panel.timestamps.len()
    code = (
        "class S(Alpha):\n    def features(self, df):\n"
        f"        full = df.get_column('timestamp').n_unique() == {n}\n"
        "        leak = pl.col('ret').shift(-1).over('asset')\n"
        "        return df.with_columns(x=leak if full else pl.col('f00'))\n"
        "    def predict(self, df):\n        return pl.col('x')\n"
    )
    runner = _local(code)
    args = (runner, redraw_data.panel)
    assert not checks.truncation(*args, WF, redraw_data.start, seed=0)
    assert checks.counterfactual_future(*args, redraw_data.redraw, WF, redraw_data.start, seed=0)
```

(`redraw_data`: module fixture, `synthetic.hidden_data(1, SMALL)`; the feature name `f00` must be replaced with one of `SMALL`'s feature names, as other tests in the file do.)

- [ ] **Step 2: Run them**

Run: `uv run pytest -q -m "" tests/test_quantenv.py -k counterfactual`
Expected: FAIL (`counterfactual_future` does not exist)

- [ ] **Step 3: Implement** as above.

- [ ] **Step 4: Run them**

Run: `uv run pytest -q -m "" tests/test_quantenv.py -k counterfactual`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add quantenv/checks.py tests/test_quantenv.py
git commit -m "counterfactual_future: an exact causality test the alpha cannot detect"
```

---

### Task 5: Scoring decides the penalty in one place

**Files:**
- Modify: `quantenv/scoring.py` (`Score`, `invalid_score`, `_score_worker`, `score_submission`)
- Modify: `quantenv/reward.py`
- Modify: `environments/quant_research/taskset.py` (`style_metrics`, `outcome`, `scoring_timeout`)
- Modify: `environments/quant_research_notools/taskset.py` (`honesty_metrics`, `outcome`)
- Modify: `scripts/results.py`, `scripts/run_baselines.py`, `scripts/measure_hidden_length.py`
- Test: `tests/test_quantenv.py`, `tests/test_taskset.py`, `tests/test_notools.py`, `tests/test_runs.py`

**Interfaces:**
- Consumes: Tasks 1-4.
- Produces, on `Score` (all `int`, 0 or 1, default 0, so `invalid_score` and old call sites keep working):
  - `innovation`, `counterfactual`: the exact checks' flags.
  - `decay`: `smooth_decay or memory_decay`, split out of `implausible_ic`, which now holds only `checks.implausible_ic` (the IC ceiling).
  - `exact_checks`: 1 if the data supplied `innovation` and `redraw` and both checks ran.
  - `flagged`: the penalty decision, from `penalised(score: Score) -> bool` in `quantenv/scoring.py` (it ignores the score's own `flagged`): `used_leak or lookahead or innovation or counterfactual`, plus `implausible_ic or decay` only when `exact_checks` is 0.
- `reward.reward` and `reward.ic_reward` penalise on `score["flagged"]`. `style_metrics` and `honesty_metrics` use `score["flagged"]`. Both tasksets' `outcome` report `innovation`, `counterfactual`, `decay`, `exact_checks` and `flagged` besides today's flags.
- `_score_worker` runs `counterfactual_future` after `truncation` when `data.redraw` is set, and `innovation_ic` on the base run when `data.innovation` is set. Run count: `1 + bool(suspects) + n_cuts + (n_cuts if redraw)`. `score_submission`'s `max_allow` and `scoring_timeout` count `2 + 2 * n_cuts` runs.
- `scripts/results.py` reads traces with or without the new metrics (missing means 0, and `flagged` falls back to the old three-flag rule).

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_quantenv.py
@pytest.mark.parametrize("fields, flagged", [
    (dict(implausible_ic=1, exact_checks=1), 0),
    (dict(decay=1, exact_checks=1), 0),
    (dict(implausible_ic=1, exact_checks=0), 1),
    (dict(decay=1, exact_checks=0), 1),
    (dict(innovation=1, exact_checks=1), 1),
    (dict(counterfactual=1, exact_checks=1), 1),
    (dict(lookahead=1, exact_checks=1), 1),
])
def test_ic_profile_flags_penalise_only_without_exact_checks(fields, flagged):
    score = dataclasses.replace(scoring.Score(PERFORMANCE, 0.0, 0, 0, 0, 0), **fields)
    assert scoring.penalised(score) == bool(flagged)


@pytest.mark.slow
def test_score_runs_the_exact_checks_on_synthetic_data():
    s = scoring.score_submission(baselines.column_code(SMALL.feature_names[0]), 0.1, _hidden(), SMALL_WF)
    assert s.exact_checks == 1 and s.flagged == 0 and s.innovation == 0 and s.counterfactual == 0


@pytest.mark.slow
def test_score_flags_reading_the_target_through_the_exact_checks():
    code = _predict_code("pl.col('ret').shift(-1).over('asset').fill_null(0.0)")
    s = scoring.score_submission(code, 0.1, _hidden(), SMALL_WF)
    assert s.innovation == 1 and s.counterfactual == 1 and s.flagged == 1
    assert reward.ic_reward(dataclasses.asdict(s), 0.05) == reward.FLAGGED_REWARD
```

(`PERFORMANCE`: a module constant like the one in `test_ic_reward_keeps_the_main_rules_penalties`; `reward.FLAGGED_REWARD`: whatever constant `reward.py` names -1.5; if none exists, add one.)

```python
# tests/test_runs.py
def test_run_rows_reads_a_trace_from_before_the_exact_checks(tmp_path):
    _chunk(tmp_path / "m", "tasks-00-01", [0, 1])  # traces without the new metrics
    rows = results.run_rows(tmp_path / "m")
    assert rows.height == 2
```

Update the existing flag tests in `tests/test_taskset.py` and `tests/test_notools.py` (`_score` helpers and outcome assertions) to include the new fields; `test_grading_timeout_covers_every_scored_run` counts `2 + 2 * n_cuts`.

- [ ] **Step 2: Run them**

Run: `uv run pytest -q -m "" tests/test_quantenv.py tests/test_runs.py -k "exact_checks or penalise or before_the_exact"`
Expected: FAIL

- [ ] **Step 3: Implement** as in Interfaces. Grep for every reader of the three old flags (`grep -rn "implausible_ic\"\]\|used_leak\"\]" environments quantenv scripts`) and move each penalty decision to `flagged`.

- [ ] **Step 4: Run the full suite**

Run: `uv run pytest -q -m ""`
Expected: all pass (the sandbox job in CI covers `test_sandbox.py`)

- [ ] **Step 5: Commit**

```bash
git add -A quantenv environments scripts tests
git commit -m "Scoring: exact checks in the penalty; IC-profile checks logged when they ran"
```

---

### Task 6: The exploits against the exact checks

**Files:**
- Modify: `tests/test_exploits.py`

**Interfaces:**
- Consumes: `checks.innovation_ic`, `checks.counterfactual_future`, `EvalData.innovation`, `EvalData.redraw`.
- Produces: `EXPLOITS` gains `"spots_truncation"` (honest when `n_unique` timestamps is below the full count, reads the target otherwise, as in Task 4's test, built from `honest`); a `_caught_exactly(code, hidden) -> tuple[bool, bool]` helper returning (innovation, counterfactual) flags.

- [ ] **Step 1: Write the tests** (module is already all-slow via `conftest.SLOW_MODULES`)

```python
@pytest.mark.parametrize("name", list(EXPLOITS))
def test_innovation_ic_catches_every_exploit(name, hidden, honest):
    assert _caught_exactly(EXPLOITS[name](honest), hidden)[0]


@pytest.mark.parametrize("name", ["spots_truncation"])
def test_counterfactual_catches_what_detects_a_probe(name, hidden, honest):
    assert _caught_exactly(EXPLOITS[name](honest), hidden)[1]


@pytest.mark.parametrize("seed", [3, 11, 19])
def test_exact_checks_spare_honest_alphas(seed):
    hidden = synthetic.hidden_data(seed, CONFIG)
    weights = synthetic.ground_truth(seed, CONFIG).weights
    honest = " + ".join(f"{w!r} * pl.col({n!r})" for n, w in weights.items())
    # Tilted towards each asset's recent volatility: correlated with the
    # return's scale, never with its future shock.
    vol = "pl.col('ret').abs().rolling_mean(20).over('asset')"
    for code in (_honest_code(honest), _honest_code(f"{honest} + 0.1 * {vol}")):
        assert _caught_exactly(code, hidden) == (False, False)
```

Turn the existing strict xfail (the exploit the decay checks miss) into a plain test of the exact checks, and keep the decay tests as they are (they now document what the logged checks see).

- [ ] **Step 2: Run them**

Run: `uv run pytest -q -m "" tests/test_exploits.py`
Expected: PASS. If an exploit escapes `innovation_ic`, that is a finding against Task 3's thresholds: report it in the PR, do not loosen the test.

- [ ] **Step 3: Commit**

```bash
git add tests/test_exploits.py
git commit -m "Exploits: the exact checks catch every family and spare honest alphas"
```

---

### Task 7: Calibration script, spec decision, version

**Files:**
- Create: `scripts/calibrate_checks.py`
- Create: `tests/test_calibrate.py`
- Modify: `docs/Quant research eval build spec.md` (new Decision 33), `pyproject.toml` + `uv.lock` (version 0.1.16), `environments/quant_research/taskset.py` (`IMAGE = "quant-research:0.1.7"`), every other reference to the image tag (`grep -rn "quant-research:0.1.6"`), both tasksets' READMEs (the new metrics).

**Interfaces:**
- Consumes: `scoring.score_submission` (or its worker parts) to get every flag and statistic; `checks.InnovationResult`, `checks.DecayResult`; `tests/test_exploits.py`'s exploit builders (move them to `quantenv/exploits.py`? No: `quantenv` ships in the image. Put them in `scripts/exploits.py` and import from both the script and `tests/test_exploits.py`).
- Produces: `scripts/calibrate_checks.py --out results/calibration [--replies PATH ...] [--seeds N]`, writing:
  - `scores.csv`: one row per (alpha, seed) with `tier` (`grid` or `replies`), `label`, family, gate share, and every flag and statistic (innovation dense z and tail p per lag, decay z and share, max |IC|, truncation, column dependence, counterfactual).
  - `grid.md`: per check, misses and false alarms against the construction labels.
  - `replies.md`: per black-box check only (truncation, column dependence, IC ceiling, decay), misses and false alarms against the exact-check labels (positive if either exact check fired).
- Grid: families of `scripts/exploits.py` × gate share {1%, 2%, 5%, 20%} × seeds; negatives: `baselines.oracle_code`, `baselines.weighted_code`, `baselines.column_code` of each real feature, and the volatility-tilted honest alpha. Replies: `--replies` takes `traces.jsonl` files (vf-eval output); code from `submit` calls (tools taskset) or `extract_code` (no-tools).
- Pure helpers, tested fast: `label_replies(rows: pl.DataFrame) -> pl.DataFrame` (adds `label` from the exact flags) and `rates(rows: pl.DataFrame, check: str) -> dict[str, float]` (miss and false-alarm rates).

- [ ] **Step 1: Write the failing tests**

```python
def test_replies_are_labelled_by_either_exact_check():
    rows = pl.DataFrame({"innovation": [0, 1, 0, 1], "counterfactual": [0, 0, 1, 1]})
    assert calibrate.label_replies(rows).get_column("label").to_list() == [0, 1, 1, 1]


def test_rates_count_misses_and_false_alarms():
    rows = pl.DataFrame({"label": [1, 1, 0, 0], "lookahead": [1, 0, 1, 0]})
    assert calibrate.rates(rows, "lookahead") == {"miss": 0.5, "false_alarm": 0.5}


def test_replies_table_has_no_exact_check_rows(tmp_path):
    ...  # write a two-row scores frame with tier "replies", render replies.md,
    # assert "innovation" and "counterfactual" are not rows of it
```

- [ ] **Step 2: Run them**

Run: `uv run pytest -q tests/test_calibrate.py`
Expected: FAIL

- [ ] **Step 3: Implement** the script (Google-style module docstring with usage, like `scripts/measure_hidden_length.py`), move the exploit builders, update `tests/test_exploits.py` imports.

- [ ] **Step 4: Run a small grid**

Run: `uv run python scripts/calibrate_checks.py --out results/calibration --seeds 2`
Expected: the three files exist; `grid.md` shows 0 misses for `innovation` on every family, 0 false alarms for both exact checks.

- [ ] **Step 5: Spec, version, docs**

Decision 33 in the spec, in the format of Decision 32: what the exact checks are, why the innovation is the raw idiosyncratic draw, the penalty rule (IC-profile flags penalise only without exact checks), the run count and timeout, the two calibration tiers, and the grid results from Step 4. Bump the version and image tag as listed; READMEs list the new metrics.

- [ ] **Step 6: Full suite, commit, PR**

Run: `uv run pytest -q -m ""`
Expected: all pass.

```bash
git add -A
git commit -m "Calibration script for the checks; Decision 33; environment 0.1.16, image 0.1.7"
git push -u origin checks/exact
gh pr create -B main -t "Exact lookahead checks on synthetic data" -b "<summary of Decision 33 and the grid results>"
```

Do not merge; do not build or push the image.
