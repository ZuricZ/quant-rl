# Realistic Signal Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** The simulator plants its signal in transforms of the raw columns, with weights that drift, decay, die and are born, so that IC-weighting raw columns stops being a good alpha.

**Architecture:** All market mechanics stay in `quantenv/sources/synthetic.py`: `_world` draws a `Transform` and a `Life` per real feature, `_target` builds the signal from transformed columns times per-period weight paths, and the per-period draws carry the drift shocks so the visible prefix and `redraw` stay exact. `quantenv/baselines.py` learns to write the oracle's transforms as polars; `scripts/run_baselines.py` gains a `transform_template` baseline for calibration.

**Tech Stack:** Python 3.12, polars 2.1, numpy (draws only), pytest, uv; tests that need verifiers run in WSL.

**Spec:** `docs/superpowers/specs/2026-12-06-realistic-signal-design.md`

## Global Constraints

- Polars expressions only; numpy only to draw random numbers (CLAUDE.md).
- Simulator knowledge only in `quantenv/sources/`; `quantenv/baselines.py` reads only the ground truth it is handed.
- Every recursion causal: the visible panel is an exact prefix of the full one (`test_visible_panel_is_a_prefix_of_the_full_one`), and `redraw` keeps every draw at or before its cut apart from the target's own shocks.
- Every new mechanism is a `Config` field and `PLAIN` turns it off.
- Google docstrings; `X | None`; no `from __future__ import annotations`; no `math.nan`; `uvx ruff check --select UP` clean.
- Never add golden or e2e tests to CI; run `uv run pytest -m golden` after changing the market (Task 8).
- Targets (spec, Success criteria): oracle hidden net Sharpe median 1.5 to 2.5 over the 30 eval tasks; `template` median at most a third of the oracle's; `transform_template` between them and at least twice `template`.
- Commit as ZuricZ, on branch `sim/realistic-signal`; no Co-Authored-By lines.
- `CLASSIC` reproduces `main`'s market bit for bit: `tests/test_markets.py` (Task 0) passes after every task. `DEFAULT_CONFIG` is `REALISTIC`; task configs default to `market = "realistic"` (spec, "Two named markets").
- New random draws never shift existing streams: `_world`'s new draws come after all existing ones; per-period drift shocks come from a new child stream (`_streams` spawns 4 instead of 3; children 0 to 2 are unchanged), drawn only when `drift_sd > 0`.

## Review Focus

1. A seed with no noise column left for a `conditional` term (few features, many real ones): expect the draw to fall back to another kind, never a crash. Test in Task 1.
2. `redraw` with the drift shocks: an honest oracle must not be flagged by the counterfactual check, so the per-period drift draws after the cut must be fresh and those before kept. Test in Task 3.
3. Noise variance staying positive when drift doubles a weight (`a_j` near 2) in the "on" regime: expect a clear `ValueError` at `_world` time if the planted signal variance at twice the weights reaches 1. Test in Task 3.
4. Intraday bars (`Config.bar` set): windows count periods, so everything works on a Datetime timestamp. Test in Task 2.
5. Short visible periods (`SMALL_MARKET`, 1,200 periods): death and birth times and decay tau scale with `n_visible`, so every life event lands inside the visible data. Test in Task 1.

---

### Task 0: Fingerprint today's market

**Files:**
- Create: `scripts/fingerprint_market.py`, `tests/data/market_fingerprint.json`, `tests/test_markets.py`

**Interfaces:**
- Produces: `fingerprint(config: synthetic.Config, seeds: list[int]) -> dict[str, Any]` in `scripts/fingerprint_market.py` (also importable by the test): per seed, the SHA-256 of `generate(seed, config, hidden=True).panel.frame.write_ipc(None)` bytes, of the innovation frame, and the ground truth's pre-existing fields (`real`, `noise`, `leaky`, `planted_ic`, `weights`, `interaction`, `interaction_weight`, `ret_signal`) as JSON; plus the same for eval task variations 0, 1 and 5 (`task_config(variation_seed(i, "eval", dataset_seed(i, "fingerprint", "eval")))` on a market with `n_hidden=500` to stay fast).

- [ ] **Step 1:** On this branch before any generator edit (it equals `main` there), write the script and run `uv run python scripts/fingerprint_market.py > tests/data/market_fingerprint.json` on `synthetic.DEFAULT_CONFIG` shrunk to `n_assets=50, n_visible=300, n_hidden=200`, seeds 0 to 2.
- [ ] **Step 2:** Write `tests/test_markets.py::test_classic_market_matches_main`: `fingerprint(CLASSIC_SMALL, [0, 1, 2]) == json.load(...)`, where for now `CLASSIC_SMALL` shrinks `synthetic.DEFAULT_CONFIG`; Task 1 switches it to `synthetic.CLASSIC`.
- [ ] **Step 3:** Run `uv run pytest tests/test_markets.py -q`. Expected: PASS.
- [ ] **Step 4: Commit**

```bash
git add scripts/fingerprint_market.py tests/data/market_fingerprint.json tests/test_markets.py
git commit -m "Pin today's market with a fingerprint test"
```

---

### Task 1: Draw transforms and lives per real feature

**Files:**
- Modify: `quantenv/sources/synthetic.py` (`Config`, `PLAIN`, `GroundTruth`, `_world`)
- Test: `tests/test_generator.py`

**Interfaces:**
- Produces:
  - `Transform(kind: str, window: int = 0, other: str | None = None, sign: float = 1.0, center: float = 0.0, scale: float = 1.0)`, frozen dataclass; `kind` in `TRANSFORM_KINDS = ("level", "change", "deviation", "conditional", "extremes")`; `window` is k for `change`, L for `deviation`; `other` the conditioning noise column of `conditional`; `sign` +1 or -1 for `extremes`; `center` the constant removed (rho for `conditional`, sqrt(2/pi) for `extremes`, else 0) and `scale` the stationary standard deviation divided out. Task 1 leaves `center` and `scale` at their defaults; Task 2 sets them in `_world`, so the oracle code (Task 4) can write them as literals.
  - `Life(kind: str, tau: float = 0.0, at: int = 0)`, frozen dataclass; `kind` in `LIFE_KINDS = ("steady", "decay", "death", "birth")`; `tau` in periods for `decay`; `at` the period index (from the first visible period) of a death or birth.
  - `GroundTruth.transforms: dict[str, Transform]` and `GroundTruth.lives: dict[str, Life]`, one entry per real feature, default `{}` (all level and steady).
  - New `Config` fields and defaults: `transform_mix: tuple[tuple[str, float], ...] = (("level", 0.15), ("change", 0.30), ("deviation", 0.30), ("conditional", 0.10), ("extremes", 0.15))`, `change_windows = (5, 20, 60)`, `deviation_windows = (20, 60, 120)`, `change_persistence = (0.995, 0.999)`, `deviation_persistence = (0.98, 0.995)`, `decay_prob = 0.4`, `death_prob = 0.15`, `birth_prob = 0.15`, `decay_loss = (0.4, 0.6)` (share of strength lost within the visible period), `event_range = (0.5, 0.9)` (share of the visible period), `drift_persistence = 0.995`, `drift_sd = 0.3`.
  - `PLAIN` sets `transform_mix=(("level", 1.0),)`, `decay_prob=death_prob=birth_prob=0.0`, `drift_sd=0.0`.
  - `CLASSIC = dataclasses.replace(Config(), transform_mix=(("level", 1.0),), decay_prob=0.0, death_prob=0.0, birth_prob=0.0, drift_sd=0.0)`, `REALISTIC = Config()`, `DEFAULT_CONFIG = REALISTIC`, `MARKETS: dict[str, Config] = {"classic": CLASSIC, "realistic": REALISTIC}`. `LEAKY` derives from `CLASSIC` (the leak machinery's tests predate the realistic market). `tests/test_markets.py` switches `CLASSIC_SMALL` to shrink `synthetic.CLASSIC`.
  - The persistence of a `change` or `deviation` feature's own component is drawn from `change_persistence` or `deviation_persistence` and overrides `_World.persistence` for it.

- [ ] **Step 1: Write the failing tests** in `tests/test_generator.py`:

```python
def test_plain_features_are_level_and_steady():
    truth = synthetic.ground_truth(SEED, synthetic.PLAIN)
    assert all(t.kind == "level" for t in truth.transforms.values())
    assert all(life.kind == "steady" for life in truth.lives.values())


def test_transform_and_life_draws_follow_the_mix():
    kinds, lives = collections.Counter(), collections.Counter()
    for seed in range(400):
        truth = synthetic.ground_truth(seed)
        kinds.update(t.kind for t in truth.transforms.values())
        lives.update(life.kind for life in truth.lives.values())
    total = sum(kinds.values())
    assert kinds["change"] / total == pytest.approx(0.30, abs=0.05)
    assert kinds["extremes"] / total == pytest.approx(0.15, abs=0.04)
    assert lives["decay"] / total == pytest.approx(0.40, abs=0.05)
    assert lives["death"] / total == pytest.approx(0.15, abs=0.04)


def test_conditional_uses_a_noise_column_and_falls_back_without_one():
    for seed in range(200):
        truth = synthetic.ground_truth(seed)
        for t in truth.transforms.values():
            if t.kind == "conditional":
                assert t.other in truth.noise
    crowded = dataclasses.replace(synthetic.DEFAULT_CONFIG, n_features=5, n_real=4,
                                  transform_mix=(("conditional", 1.0),))
    truth = synthetic.ground_truth(SEED, crowded)  # no noise column left
    assert all(t.kind != "conditional" or t.other in truth.noise for t in truth.transforms.values())


def test_life_events_land_inside_the_visible_period():
    for seed in range(100):
        truth = synthetic.ground_truth(seed, SMALL_MARKET)
        for life in truth.lives.values():
            if life.kind in ("death", "birth"):
                assert 0.5 * 1_200 <= life.at <= 0.9 * 1_200
            if life.kind == "decay":
                assert 0.4 <= 1 - math.exp(-1_200 / life.tau) <= 0.6
```

- [ ] **Step 2: Run them to verify they fail**

Run: `uv run pytest tests/test_generator.py -k "plain_features_are_level or mix or conditional_uses or life_events" -q`
Expected: FAIL with `AttributeError: 'GroundTruth' object has no attribute 'transforms'`.

- [ ] **Step 3: Implement** the dataclasses, the `Config` fields and `_world`'s draws. Draw from `_world`'s metadata stream after every existing draw, so existing seeds keep their roles, ICs and market. A `conditional` draw with no noise column falls back to `change`. `tau = -n_visible / log(1 - loss)` with `loss` from `decay_loss`. Decay, death and birth are exclusive: one uniform draw against the three probabilities.

- [ ] **Step 4: Run the generator and fingerprint tests**

Run: `uv run pytest tests/test_generator.py tests/test_markets.py -q`
Expected: all pass (existing tests unchanged: the signal does not use the draws yet; `CLASSIC` matches the fingerprint).

- [ ] **Step 5: Commit**

```bash
git add quantenv/sources/synthetic.py tests/test_generator.py
git commit -m "Generator: draw a transform and a life per real feature"
```

---

### Task 2: Plant the signal in transforms

**Files:**
- Modify: `quantenv/sources/synthetic.py` (`_World`, `_world`, `_target`, `Synthetic`, `generate`)
- Test: `tests/test_spec.py` (planted-IC tests live there), `tests/test_generator.py`

**Interfaces:**
- Consumes: `Transform`, `GroundTruth.transforms` (Task 1).
- Produces:
  - `transformed(name: str, transform: Transform, asset: str) -> pl.Expr` (module-level, public: the oracle code in Task 4 must produce the same values): the unit-variance transformed column, per asset, causal.
  - `_World.signal_cov: dict[tuple[str, str], float]`: covariance of every pair of transformed real-feature terms (and the interaction), used for the noise variance; replaces `_World.signal_var` (signal variance at unit weight paths is `sum w_a w_b cov`).
  - `Synthetic.signal: pl.DataFrame | None`, keyed by timestamp and asset, column `SIGNAL = "_signal"`: each row's signal term before the regime strength and weight paths, kept out of the panel like `innovation`.

Exact definitions (spec, "A. Signal in transforms"), each divided by its stationary standard deviation computed in closed form from the feature's AR(1) components (own component with the drawn persistence, factor components with the factor persistence, weighted by their variance shares):

- `level`: `x_t`.
- `change`: `x_t - x_{t-k}`; an AR(1) component of variance v and coefficient phi contributes `2 v (1 - phi^k)`.
- `deviation`: `x_t - mean(x_{t-L+1..t})`; filter `h = (1 - 1/L, -1/L, ..., -1/L)`, variance `v * sum_a sum_b h_a h_b phi^|a-b|`.
- `conditional`: `x_t * c_t - rho(x, c)`; variance `1 + rho^2`.
- `extremes`: `sign * (|x_t| - sqrt(2/pi))`; variance `1 - 2/pi`.

The first rows of an asset, before a window is full, use `min_samples=1` and are standardised the same way (a short warm-up bias, like today's past-return signal). Covariances: linear filters of the shared factors via the same double sum with each factor's phi; linear against non-linear terms are 0 (odd moments of Gaussians); `extremes` against `extremes` `(2/pi)(sqrt(1 - r^2) + r * asin(r)) - 2/pi` scaled; `conditional` against `conditional` by Isserlis' theorem. The builder may compute these numerically from the filters instead, as long as Step 1's variance test holds.

- [ ] **Step 1: Write the failing tests**

In `tests/test_spec.py`, a module fixture `transform_data` generating seed 1 on a market with every realism mechanism off except the transforms (`dataclasses.replace(synthetic.PLAIN, transform_mix=synthetic.DEFAULT_CONFIG.transform_mix, n_real=6, n_assets=400, n_visible=3_000)`, `n_real=6` so most kinds appear), and:

```python
def test_each_transform_scores_its_planted_ic(transform_data):
    for name, t in transform_data.truth.transforms.items():
        ic = _ic_of(synthetic.transformed(name, t, "asset"), transform_data)
        assert ic == pytest.approx(transform_data.truth.planted_ic[name], abs=TOL)


def test_raw_columns_hide_the_transformed_signal(transform_data):
    for name, t in transform_data.truth.transforms.items():
        if t.kind in ("change", "conditional", "extremes"):
            raw = _ic_of(pl.col(name), transform_data)
            assert abs(raw) < 0.3 * transform_data.truth.planted_ic[name]


def test_standardised_return_has_unit_variance(transform_data):
    z = transform_data.panel.frame["fwd_return"]  # return_vol 1, no factors in PLAIN
    assert z.std() == pytest.approx(synthetic.PLAIN.return_vol, rel=0.03)
```

(`_ic_of(expr, data)`: mean per-timestamp Spearman IC of `expr` computed `with_columns` on the panel frame against `fwd_return`; add it next to `_ic`.)

In `tests/test_generator.py`:

```python
def test_transforms_work_on_intraday_bars():
    config = dataclasses.replace(SMALL_MARKET, bar=dt.timedelta(minutes=5))
    frame = synthetic.generate(SEED, config).panel.frame
    assert frame["fwd_return"].null_count() == 0
```

- [ ] **Step 2: Run them to verify they fail**

Run: `uv run pytest tests/test_spec.py tests/test_generator.py -q`
Expected: FAIL with `AttributeError: module ... has no attribute 'transformed'`.

- [ ] **Step 3: Implement** `transformed`, the closed-form standard deviations and `_World.signal_cov` in `_world`, and `_target` summing `w_j * transformed(...)` (weight paths still 1). Store the unscaled signal sum in `Synthetic.signal`.

- [ ] **Step 4: Run the full suite**

Run: `uv run pytest -q`
Expected: the new tests pass. Tests that use `baselines.weighted_code(truth.weights)` as a strong honest alpha on default markets may now fail their performance assertions; list them and leave them for Task 5.

- [ ] **Step 5: Commit**

```bash
git add quantenv/sources/synthetic.py tests/test_spec.py tests/test_generator.py
git commit -m "Generator: plant the signal in transforms of the raw columns"
```

---

### Task 3: Weight paths: drift, decay, death, birth

**Files:**
- Modify: `quantenv/sources/synthetic.py` (`_draws`, `_period_states`, `_target`, `_world`)
- Test: `tests/test_generator.py`, `tests/test_quantenv.py` (redraw tests live there)

**Interfaces:**
- Consumes: `Life`, `GroundTruth.lives` (Task 1); `_World.signal_cov` (Task 2).
- Produces: per-period columns `_drift_<feature>` (standard normal draws, one per feature name, so the draw layout does not depend on roles) and `_period` (the period's index from the first visible period, an integer, from `_draws`' `offset`); `weight_path(name: str, life: Life, config: Config) -> pl.Expr` giving `m_j(t) = a_j(t) * d_j(t) * l_j(t)` per period (spec, "B. Non-stationarity").

Exact definitions: `a_j(t) = 1 + drift_sd * AR1(_drift_<j>, drift_persistence)` with `_ar1` over periods (stationary start); `d_j(t) = exp(-t / tau)` for `decay`, else 1; `l_j(t) = [t < at]` for `death`, `[t >= at]` for `birth`, else 1. The noise variance per row becomes `1 - s_t^2 * sum_ab w_a w_b m_a(t) m_b(t) cov_ab` minus the past-return weight squared, as today.

- [ ] **Step 1: Write the failing tests**

```python
def test_dead_features_stop_and_born_features_start():
    config = dataclasses.replace(synthetic.PLAIN, n_assets=400, n_visible=3_000,
                                 death_prob=0.5, birth_prob=0.5)
    seed = next(s for s in range(50) if {"death", "birth"} <= {
        life.kind for life in synthetic.ground_truth(s, config).lives.values()})
    syn = synthetic.generate(seed, config)
    for name, life in syn.truth.lives.items():
        before, after = _ic_split(syn, name, life.at)  # mean IC before and after `at`
        if life.kind == "death":
            assert before > 0.5 * syn.truth.planted_ic[name] and abs(after) < 0.004
        if life.kind == "birth":
            assert abs(before) < 0.004 and after > 0.5 * syn.truth.planted_ic[name]


def test_decaying_features_weaken_inside_the_visible_period():
    # same pattern: first third's IC above the last third's for every decay feature,
    # on decay_prob=1.0, n_assets=400, n_visible=3_000


def test_drift_moves_weights_but_plain_has_none():
    # weight_path for a steady feature on DEFAULT has std across periods within
    # drift_sd * (1 +- 0.3); on PLAIN it is exactly 1.


def test_noise_variance_must_stay_positive():
    config = dataclasses.replace(synthetic.DEFAULT_CONFIG, real_ic_range=(0.3, 0.3))
    with pytest.raises(ValueError, match="signal variance"):
        synthetic.generate(SEED, config)
```

In `tests/test_quantenv.py`, next to the existing redraw tests:

```python
def test_redraw_keeps_drift_before_the_cut_and_redraws_after():
    # redraw(seed, SMALL_MARKET, cut, 7): features and ret equal up to cut,
    # and an oracle alpha (baselines.oracle_code, Task 4; until then the
    # weighted raw columns) is not flagged by the counterfactual check.
```

- [ ] **Step 2: Run them to verify they fail**

Run: `uv run pytest tests/test_generator.py tests/test_quantenv.py -k "dead or decaying or drift or noise_variance or redraw" -q`
Expected: FAIL (no weight paths yet).

- [ ] **Step 3: Implement** the per-period draws, `weight_path`, the time-varying noise variance and the `ValueError` ("signal variance") raised in `_world` when `4 * sum w_a w_b cov_ab` (the variance at doubled weights) is at least 1. Add `_drift_*` to the columns `redraw` splices (they are per-period draws, so `_splice` handles them once they are in `_draws`).

- [ ] **Step 4: Run the full suite**

Run: `uv run pytest -q`
Expected: new tests pass; `test_visible_panel_is_a_prefix_of_the_full_one` passes; remaining failures only the Task 5 list.

- [ ] **Step 5: Commit**

```bash
git add quantenv/sources/synthetic.py tests/test_generator.py tests/test_quantenv.py
git commit -m "Generator: drift, decay, death and birth of signal weights"
```

---

### Task 4: The oracle writes the transforms

**Files:**
- Modify: `quantenv/baselines.py` (`oracle_code`, new `transform_template_code`)
- Test: `tests/test_quantenv.py`

**Interfaces:**
- Consumes: `GroundTruth.transforms`, `GroundTruth.lives`, `synthetic.transformed` semantics (Task 2), `Life` (Task 1).
- Produces:
  - `oracle_code(truth, schema, n_visible: int) -> str`: the true transforms in `features` (each as a polars expression `.over(asset)`, standardised like `transformed`), weighted in `predict` by `w_j * d_j(n_visible)`, dropping features dead by `n_visible` and keeping born ones at full weight; interaction and past-return terms as today. `n_visible` is new and required; every caller passes `config.n_visible`.
  - `transform_template_code(features: list[str], cap: float = 0.1) -> str`: per column the candidates `level`, `change` k in (5, 20, 60), `deviation` L in (20, 60), `extremes` (`|x - mean|` per asset, both signs through the IC sign), cast to Float32; `fit` measures each candidate's mean rank IC on the training rows, keeps each column's best by |IC| below `cap`, weights by IC.

- [ ] **Step 1: Write the failing tests**

```python
def test_oracle_matches_the_planted_signal():
    config = dataclasses.replace(SMALL_MARKET, drift_sd=0.0, decay_prob=0.0,
                                 death_prob=0.0, birth_prob=0.0)
    syn = synthetic.generate(1, config)
    code = baselines.oracle_code(syn.truth, syn.panel.schema, config.n_visible)
    predictions = _predict_all(code, syn.panel)  # features + predict on the whole panel
    joined = predictions.join(syn.signal, on=["timestamp", "asset"])
    assert joined.select(pl.corr("prediction", synthetic.SIGNAL)).item() > 0.999


def test_transform_template_runs_and_beats_the_raw_template():
    data = synthetic.hidden_data(1, SMALL_MARKET)
    features = list(SMALL_MARKET.feature_names)
    raw = scoring.backtest(baselines.template_code(features), lambda: data, SMALL_WF)
    smart = scoring.backtest(baselines.transform_template_code(features), lambda: data, SMALL_WF)
    assert smart.ic > raw.ic
```

- [ ] **Step 2: Run them to verify they fail**

Run: `uv run pytest tests/test_quantenv.py -k "oracle_matches or transform_template" -q`
Expected: FAIL (`oracle_code()` missing `n_visible`; no `transform_template_code`).

- [ ] **Step 3: Implement** both, reusing `weighted_code`'s term layout. The oracle writes each transform's `center` and `scale` (Task 2 set them) as literals, so its features equal `synthetic.transformed` without importing the simulator.

- [ ] **Step 4: Run the full suite**

Run: `uv run pytest -q`
Expected: new tests pass.

- [ ] **Step 5: Commit**

```bash
git add quantenv/baselines.py quantenv/sources/synthetic.py tests/test_quantenv.py
git commit -m "Baselines: the oracle writes the transforms; add the transform template"
```

---

### Task 5: Honest alphas in tests and scripts follow the new market

**Files:**
- Modify: the tests listed in Tasks 2 and 3 (from the earlier grep: `tests/test_exploits.py:52,154`, `tests/test_quantenv.py:717,751,769`, `tests/test_sandbox.py:59`, `tests/test_spec.py:126,135`, `tests/test_taskset.py:548`), `scripts/calibrate_checks.py:214,233`, `scripts/measure_decay_checks.py:170`, `scripts/measure_hidden_length.py:80`, `scripts/pin_verdicts.py:85`, `scripts/run_baselines.py` (`codes`).

**Interfaces:**
- Consumes: `baselines.oracle_code(truth, schema, n_visible)` (Task 4).

- [ ] **Step 1:** Where a test or script uses the raw weighted columns as *the strong honest alpha*, use `oracle_code`. Where it uses them as *an honest alpha whose strength does not matter* (check false-alarm tests), keep them. Each replacement states which in its comment.
- [ ] **Step 2:** `run_baselines.codes` adds `"transform_template": baselines.transform_template_code(features)` and passes `market.n_visible` to `oracle_code`.
- [ ] **Step 3: Run the full suite**

Run: `uv run pytest -q`
Expected: all pass.

- [ ] **Step 4: Commit**

```bash
git add tests scripts
git commit -m "Tests and scripts: the oracle is the strong honest alpha"
```

---

### Task 6: Tasks name their market

**Files:**
- Modify: `environments/quant_research/taskset.py` (`QuantResearchTaskConfig`, the task data next to `variation`, `prompt_values` and `run_rows` callers), `environments/quant_research_notools/taskset.py`, `environments/quant_research/grade.py:45`, `environments/quant_research/servers/research.py:244`, `scripts/run_baselines.py` (`--market`), `scripts/run_models.py` if it builds task configs, the TOML configs under `runs/` (add `market = "realistic"` where the task config is set).
- Test: `tests/test_taskset.py`, `tests/test_notools.py`

**Interfaces:**
- Consumes: `synthetic.MARKETS` (Task 1).
- Produces: `QuantResearchTaskConfig.market: Literal["classic", "realistic"] = "realistic"` (and the no-tools config's); the task's market name stored in its data beside `variation`; every `synthetic.task_config(variation)` call becomes `synthetic.task_config(variation, synthetic.MARKETS[market])`; a task that does not vary uses `synthetic.MARKETS[market]` itself.

- [ ] **Step 1: Write the failing tests**

```python
def test_tasks_default_to_the_realistic_market():
    task = next(iter(QuantResearchTaskset(_config())))
    assert task.data.market == "realistic"


@pytest.mark.parametrize("market", ["classic", "realistic"])
def test_grader_and_tools_use_the_tasks_market(market):
    # A task built with market=market: the grader's and the tool server's
    # task_config equal synthetic.task_config(variation, synthetic.MARKETS[market]).
```

Same pair for the no-tools taskset in `tests/test_notools.py`.

- [ ] **Step 2:** Run `uv run pytest tests/test_taskset.py tests/test_notools.py -q`. Expected: the new tests FAIL.
- [ ] **Step 3:** Implement as in Interfaces. `run_baselines.py --market` defaults to `realistic` and is written in the output rows.
- [ ] **Step 4:** Run `uv run pytest -q`. Expected: all pass.
- [ ] **Step 5: Commit**

```bash
git add environments scripts runs tests
git commit -m "Tasks name their market; realistic by default, classic for old runs"
```

---

### Task 7: Calibrate to the targets

**Files:**
- Modify: `quantenv/sources/synthetic.py` (`Config` defaults only: `real_ic_range`, `n_real`, `transform_mix`)
- Create: `results/realistic-signal/baselines.md`, `results/realistic-signal/baselines.csv`

- [ ] **Step 1:** Run `uv run python scripts/run_baselines.py --secret calibration --split eval --tasks 30 --workers 8 --market realistic --out results/realistic-signal/baselines.csv`, and the same with `--market classic` into `baselines-classic.csv` for the comparison. The secret only picks the datasets; the eval tasks' variation is fixed by index, so a public calibration secret gives the same distribution as the training secret without exposing it.
- [ ] **Step 2:** Compare medians with the Global Constraints targets. Adjust, in this order, `n_real` (more real features lowers the share a level feature carries), the `level` share of `transform_mix`, then `real_ic_range`; rerun. Stop when all three targets hold.
- [ ] **Step 3:** Write `results/realistic-signal/baselines.md`: the final defaults, the median and quartiles of each baseline, and the runs it took.
- [ ] **Step 4:** Run `uv run pytest -q`. Expected: all pass.
- [ ] **Step 5: Commit**

```bash
git add quantenv/sources/synthetic.py results/realistic-signal
git commit -m "Calibrate the realistic market: oracle median 1.5 to 2.5"
```

---

### Task 8: Checks still hold; spec; versions

**Files:**
- Modify: `docs/Quant research eval build spec.md` (new Decision; the market section), `results/calibration/*` (regenerated), `pyproject.toml` (version), the image tag constant in `environments/quant_research/taskset.py` (`IMAGE`), `README.md` if it states the market.

- [ ] **Step 1:** Run `uv run pytest -m golden` and `uv run python scripts/calibrate_checks.py` (writes `results/calibration/`). Expected: no honest alpha flagged, every exploit flagged (spec, Success criterion 4). If an honest alpha is flagged, stop and report: that is a design question, not a tuning one.
- [ ] **Step 2:** Spec: a new numbered Decision "Realistic signal" summarising the design doc (transforms, lives, calibration result), and the market bullets in the Data section updated; link the design doc and `results/realistic-signal/`.
- [ ] **Step 3:** Bump the Hub environment version in `pyproject.toml` and `IMAGE` to the next tag (`quant-research:0.1.8`). Do not push the image or the environment: the owner does, or asks.
- [ ] **Step 4:** Run `uv run pytest -q` and `uvx ruff check --select UP`. Expected: all pass, ruff clean.
- [ ] **Step 5: Commit, push the branch, open the PR**

```bash
git add -A docs results pyproject.toml environments README.md
git commit -m "Spec: realistic signal decision; image 0.1.8"
git push -u origin sim/realistic-signal
gh pr create --base main --title "Realistic signal: transforms and non-stationarity" --body "..."
```

PR body: the problem (IC-weighting raw columns was near optimal), the design link, the calibration table, golden-set result, and the follow-up: re-run Qwen3.6-35B-A3B and Qwen3.5-9B on the new market once OpenRouter is topped up and the image pushed.
