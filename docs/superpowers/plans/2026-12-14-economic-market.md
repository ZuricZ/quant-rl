# Economic Market Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A third named market, `economic`, built from price formation (news drift, value, flow reversal, factor momentum, attention, crowding), with named columns, closed-form ICs, realism checked against real data, and an oracle; selectable everywhere through the existing `market` option. No briefs yet.

**Architecture:** A new generator module, `quantenv/sources/economic.py`, with its own `Config` and `Truth`, beside the untouched `synthetic.py`. Helpers both generators need move to `quantenv/sources/common.py`. `synthetic`'s public entry points (`generate`, `visible_data`, `hidden_data`, `ground_truth`, `task_config`) delegate to `economic` when given an `economic.Config`, so tasksets, tools, grader and scripts work unchanged. Closed forms live in `quantenv/sources/economic_ic.py`; the stylised-fact statistics, which must work on real data too, in `quantenv/realism.py`.

**Tech Stack:** Python 3.12, polars, numpy (seeded RNG only), pytest, uv. `yfinance` only for the one-off realism script, run with `uv run --with yfinance`, never a project dependency.

**Spec:** `docs/superpowers/specs/2026-12-14-economic-market-design.md` (sections "The market", "Closed forms", "Two kinds of IC", "Realism", "Baselines"; "Order of work", item 1). Read it first; every formula below is from it.

## Global Constraints

- CLAUDE.md applies to every task: polars idioms, numpy only for the seeded normal/t RNG, Google docstrings, Python 3.12 annotations, `uvx ruff check --select UP` clean, no dead code, no `from __future__ import annotations`, no `math.nan`.
- After every change: `uv run pytest -q` and `uv run pytest tests/test_markets.py -q` pass. `CLASSIC` must still match its fingerprint; `REALISTIC` output must not change (its pinned verdicts in `tests/data/verdicts.json` stay valid).
- The visible panel is an exact prefix of the hidden one; every recursion is causal; `redraw` keeps every draw up to its cut and redraws the target's own shocks at the cut; each new kind of draw has its own seed stream (spawn more children; never reorder existing ones).
- Every hidden state starts in its stationary distribution (no warm-up bias).
- Daily bars only (`bar=None`). Largest hidden panel within today's cap (about 3.25M rows).
- `quantenv/` outside `quantenv/sources/` holds no simulator knowledge; `quantenv/realism.py` takes column names as arguments.
- Commits follow CLAUDE.md's Git section (author set there, no Claude attribution), on branch `sim/realistic-signal`.
- Real data is used only to set ranges; only summary statistics are committed, never raw Yahoo or EDGAR data. The SEC requires a declared User-Agent: the script reads it from the environment variable `SEC_USER_AGENT`, which the owner sets, and refuses to run without it; never hardcode a contact.

## Review Focus

1. **Small groups.** 100 assets over 10 industries and 3 attention levels leaves groups of a handful of assets: industry demeaning and per-level moments must not produce NaN or division by zero (an industry with one asset). Test in Task 5.
2. **Sparse columns.** `earnings_surprise` is null except on report dates, and null before an asset's first report; the checks, the `analyze` and `check` tools, and the oracle must handle nulls. Tests in Tasks 6 and 9.
3. **Infeasible draws.** A parameter draw whose shares leave no room for noise must raise `ValueError` naming the parameter, never produce NaN targets. Tests in Tasks 3 and 7.
4. **Redraw of scheduled events.** Report dates are a schedule, not a shock: `redraw` must keep them, or the redrawn panel's sparsity pattern differs and agent code can tell the probe from the real run. Test in Task 8.
5. **Generation time.** The grader builds the hidden panel inside the scoring worker; the economic hidden panel at the largest task size must build within twice the realistic market's time at the same size. Test in Task 8.

---

### Task 1: Shared helpers move to `common.py`

**Files:**
- Create: `quantenv/sources/common.py`
- Modify: `quantenv/sources/synthetic.py`
- Test: `tests/test_markets.py`, existing suite

**Interfaces:**
- Produces, in `common.py`, moved verbatim apart from explicit parameters replacing `Config`:
  - `hash_int(n_bytes: int, *parts: object) -> int` (was `_hash_int`)
  - `spearman_to_pearson(rho_s: float) -> float`
  - `unit_noise(rng: np.random.Generator, df: float | None, shape: tuple[int, int]) -> np.ndarray`
  - `ar1(value: pl.Expr, phi: float, first: pl.Expr) -> pl.Expr`
  - `keys(schema: Schema, start: dt.datetime, bar: dt.timedelta | None, n_assets: int, offset: int, n_periods: int) -> pl.DataFrame`
  - `columns(names: list[str], draws: np.ndarray) -> list[pl.Series]`
  - `splice(kept, fresh, keys, cut, at_cut) -> pl.DataFrame` (was `_splice`)
  - `Life`, `weight_path(...)` and `draw_life(...)`, taking exactly the `Config` fields today's code reads as explicit parameters.
  - The task-variation ranges `ASSETS`, `VISIBLE`, `START_YEARS`, `COST_BP` and the start-date draw `start(rng) -> dt.datetime`.
- `synthetic` keeps importable names `spearman_to_pearson`, `Life` and `weight_path`, since tests and baselines import them from there.

- [ ] **Step 1:** Move the helpers; `synthetic.py` imports them from `common`. No behaviour change.
- [ ] **Step 2:** Run `uv run pytest -q` and `uv run pytest tests/test_markets.py -q`. Expected: all pass, fingerprint unchanged.
- [ ] **Step 3:** Commit: `Move the generators' shared helpers to sources/common.py`.

---

### Task 2: Stylised facts and real-data ranges

**Files:**
- Create: `quantenv/realism.py`
- Create: `scripts/realism_targets.py`
- Create: `results/economic/realism.json` (written by the script, committed)
- Create: `results/economic/realism.md` (what was downloaded, when, biases)
- Test: `tests/test_realism.py`

**Interfaces:**
- Produces `quantenv/realism.py`:
  - `type Facts = dict[str, float]`
  - `stylised_facts(frame: pl.DataFrame, timestamp: str, asset: str, ret: str, volume: str | None = None, group: str | None = None) -> Facts` with keys:
    - `excess_kurtosis`: of returns demeaned per timestamp, pooled;
    - `acf_ret_1`: lag-1 autocorrelation of returns per asset, median over assets;
    - `acf_abs_ret_1`, `acf_abs_ret_5`, `acf_abs_ret_20`: the same for absolute returns;
    - `factor_share`: mean over timestamps of the share of cross-sectional return variance explained by the cross-sectional mean and, if `group`, the group means;
    - `volume_log_sd`, `acf_log_volume_1`, `corr_log_volume_abs_ret` when `volume` is given.
  - `type Ranges = dict[str, tuple[float, float]]`
  - `load_ranges(path: Path) -> Ranges` and `outside(facts: Facts, ranges: Ranges) -> dict[str, float]` (the facts outside their range).
- Produces `results/economic/realism.json`: `{"facts": Facts, "ranges": Ranges, "source": {...}}`. A range is the real value's 5th to 95th percentile over 200-asset bootstrap subsamples of 2,000 days, widened by 25% each side; for fundamentals (book-to-price skew, share positive) the same on EDGAR-derived values. Revisions and short-interest ranges are entered by hand with a literature citation in `realism.md`.

- [ ] **Step 1: Write the failing tests** in `tests/test_realism.py`:
  - `test_iid_normal_returns_have_no_excess_kurtosis_or_autocorrelation`: a 300×200 panel of seeded normals gives `abs(excess_kurtosis) < 0.1`, `abs(acf_ret_1) < 0.02`, `abs(acf_abs_ret_1) < 0.02`.
  - `test_clustered_volatility_shows_in_abs_returns`: returns scaled by a persistent AR(1) log-volatility give `acf_abs_ret_1 > 0.1`.
  - `test_factor_share_of_pure_group_returns_is_one`: returns equal to a group effect give `factor_share == pytest.approx(1.0)`.
  - `test_outside_lists_only_violations`.
- [ ] **Step 2:** Run `uv run pytest tests/test_realism.py -q`. Expected: FAIL (module missing).
- [ ] **Step 3:** Implement `quantenv/realism.py` with polars expressions (`group_by().agg()`, `.over()`).
- [ ] **Step 4:** Run the tests. Expected: PASS.
- [ ] **Step 5:** Implement `scripts/realism_targets.py`: download about 500 current S&P 1500 constituents' daily adjusted close and volume, 2005 to 2024, through `yfinance`, cached under the directory given by `--cache` (never committed); compute returns; sample the subsamples; call `stylised_facts` with the GICS sector as `group`; fetch EDGAR company facts for the same tickers (`StockholdersEquity`, `NetIncomeLoss`) for book-to-price and earnings yield; write the JSON. Exit with an error if `SEC_USER_AGENT` is unset.
- [ ] **Step 6:** Run `uv run --with yfinance python scripts/realism_targets.py --cache <dir> --out results/economic/realism.json` with `SEC_USER_AGENT` set by the owner. Expected: the JSON with every key above. If the network refuses a host, stop and report which; never substitute invented ranges.
- [ ] **Step 7:** Write `results/economic/realism.md`: universe, dates, survivorship and adjustment biases, the hand-entered ranges and their sources.
- [ ] **Step 8:** Commit: `Stylised facts and real-data ranges for the economic market`.

---

### Task 3: Closed forms

**Files:**
- Create: `quantenv/sources/economic_ic.py`
- Test: `tests/test_economic_ic.py`

**Interfaces:**
- Produces pure functions on floats, in standardised units (returns divided by per-asset volatility; spec, "Closed forms"):
  - `gap_variance(kappa: float, u: float, shock_var: float) -> float` = $(1-\kappa)^2 u^2 \sigma^2 / (\kappa(2-\kappa))$
  - `gap_ic2(kappa: float, u: float, shock_share: float) -> float` = $\tfrac{\kappa(1-\kappa)^2}{2-\kappa}u^2 s$, the squared IC of the predictable part $\kappa g$ (news and value)
  - `solve_underreaction(ic: float, kappa: float, shock_share: float) -> float`: the $u$ with `gap_ic2 == ic**2`, with the sign of `ic`
  - `pressure_ic2(phi: float, shock_var: float, return_var: float) -> float` = $(1-\varphi)\sigma_\xi^2 / ((1+\varphi)\operatorname{Var} r)$
  - `solve_pressure(ic: float, phi: float, other_var: float) -> float`: the $\sigma_\xi^2$ with `pressure_ic2 == ic**2` when `return_var = other_var + 2*shock_var/(1+phi)`; linear in $\sigma_\xi^2$; `ValueError` if no positive solution
  - `mixture_ic2(kappas: tuple[float, ...], weights: tuple[float, ...], u: float, shock_share: float) -> float`: $\mathbb E_i[\kappa_i^2 \operatorname{Var} g_i] / \mathbb E_i[\operatorname{Var} r_i]$ over attention levels with asset shares `weights`
  - `horizon_decay(kappa: float, h: int) -> float` = $(1-\kappa)^h$
  - `pearson_to_spearman(rho: float) -> float` = $\tfrac{6}{\pi}\arcsin(\rho/2)$
  - `proxy_ic(state_ic: float, reliabilities: tuple[float, ...]) -> float`: column IC of the optimally weighted average of proxies with independent noises, $\rho\sqrt{R}$ with $R = S/(1+S)$, $S = \sum_j R_j/(1-R_j)$
  - `factor_ic2(psis: tuple[float, ...], drift_vars: tuple[float, ...], loading_vars: tuple[float, ...], return_var: float) -> float`: $\operatorname{tr}(\Sigma_\mu\Sigma_b)/\operatorname{Var} r$ with diagonal $\Sigma_b$ and $\Sigma_\mu = \operatorname{diag}(\sigma_{\zeta,k}^2/(1-\psi_k^2))$
  - `check_room(name: str, used: float) -> float`: `1 - used`; `ValueError(f"{name}: shares sum to {used:.4f}, leaving no room for noise")` if `used >= 1`

- [ ] **Step 1: Write the failing tests** in `tests/test_economic_ic.py`:
  - `test_gap_ic_matches_the_worked_example`: `gap_ic2(0.02, 0.15, 0.4) ** 0.5 == pytest.approx(0.0093, abs=1e-4)`.
  - `test_small_kappa_approximation`: at `kappa=1e-3`, `gap_ic2 / (kappa / 2 * u**2 * s) == pytest.approx(1, rel=2e-3)`.
  - `test_solve_underreaction_round_trips`, parametrised over ICs ±0.005, ±0.015 and kappas 0.01, 0.1.
  - `test_solve_pressure_round_trips` and `test_solve_pressure_refuses_an_impossible_ic`.
  - `test_mixture_with_one_level_equals_gap_ic2`.
  - `test_proxy_ic_of_a_perfect_proxy_is_the_state_ic` (`R = 1 - 1e-12`) and `test_proxy_ic_of_two_equal_proxies` (`R_j = 0.5` each gives $\sqrt{2/3}\,\rho$).
  - `test_check_room_raises_naming_the_parameter`.
- [ ] **Step 2:** Run `uv run pytest tests/test_economic_ic.py -q`. Expected: FAIL.
- [ ] **Step 3:** Implement the functions.
- [ ] **Step 4:** Run. Expected: PASS.
- [ ] **Step 5:** Commit: `Closed-form ICs of the economic market's mechanisms`.

---

### Task 4: Config, universe, catalogue and truth

**Files:**
- Create: `quantenv/sources/economic.py`
- Test: `tests/test_economic.py`

**Interfaces:**
- Consumes: Task 1 (`common`), Task 3 (`economic_ic`).
- Produces, in `economic.py`:
  - `MECHANISMS = ("news", "value", "reversal", "factor_momentum")` and `CONDITIONS = ("attention", "crowding")`.
  - `@dataclass(frozen=True) class Config`. Defaults are starting points; Task 10 sets the final ones.
    - Shape and costs, with the names callers read today: `n_assets=200`, `n_visible=2_000`, `n_hidden=5_000`, `start=dt.datetime(2005, 1, 3)`, `bar: dt.timedelta | None = None`, `cost=2e-4`, `style="any"`, `return_vol=0.02`, `tail_df=4.0`, `vol_persistence=0.98`, `vol_of_vol=0.3`, `idio_vol_spread=0.4`.
    - Universe: `n_industries=10`, `attention_levels=(0.5, 1.0, 2.0)` (multipliers of the news κ and of the pressure size), `crowded_share=1/3`, `size_spread=1.5` (sd of log market cap).
    - Mechanisms: `news_half_life=(10, 60)`, `value_half_life=(120, 750)`, `reversal_half_life=(1, 5)`, `factor_half_life=(60, 250)` (periods); `state_ic=(0.006, 0.015)` per active mechanism; `active=(2, 4)` mechanisms on per market (inclusive); `wrong_sign_prob=0.15`; `news_share=0.4`, `value_share=0.1`, `factor_share=0.3`.
    - Columns: `n_proxies=(1, 3)` per mechanism, `reliability=(0.3, 0.9)`, `n_clutter=(2, 6)`, `report_every=63`.
    - Weight paths: `life_mix`, `drift_sd`, `drift_persistence`, `decay_loss`, `event_range` with `synthetic.REALISTIC`'s values.
    - Properties: `schema -> Schema` (features: the drawn column names, set by `task_config` through a `names: tuple[str, ...] = ()` field; empty means "draw per seed"), `periods_per_year -> float` (252.0).
  - `@dataclass(frozen=True) class ColumnSpec`: `observes: str` (a mechanism, a condition, or `"none"`), `form: str` in `("ema", "event", "level", "volume", "count", "bounded", "clutter")`, `description: str` (one line).
  - `CATALOGUE: dict[str, ColumnSpec]`: the spec's table (`analyst_revisions`, `earnings_surprise`, `guidance_change`, `book_to_price`, `earnings_yield`, `cashflow_yield`, `volume`, `turnover`, `news_count`, `short_interest`, `inst_ownership_change`; clutter `dividend_yield`, `leverage`, `asset_growth`, `accruals`, `beta_estimate`), plus the fixed columns `industry` (Enum) and `market_cap`.
  - `@dataclass(frozen=True) class MechanismTruth`: `name`, `on: bool`, `sign: float`, `half_life: float`, `rate: float` ($\kappa$, $1-\varphi$ or $1-\psi$), `strength: float` ($u$, $\sigma_\xi^2$ or the drift variance, from the inverse functions), `state_ic: float`, `column_ic: float`, `columns: tuple[str, ...]`, `reliabilities: tuple[float, ...]`, `life: Life | None`.
  - `@dataclass(frozen=True) class Truth`: `mechanisms: dict[str, MechanismTruth]`, `attention: tuple[int, ...]` and `crowded: tuple[bool, ...]` per asset, `industry: tuple[int, ...]`, `log_cap: tuple[float, ...]`, `columns: dict[str, ColumnSpec]` (this market's columns), `oracle_ic: float`; method `oracle_code(schema: Schema, n_visible: int) -> str` (Task 9).
  - `ground_truth(seed: int, config: Config) -> Truth`: draws from the metadata stream only; solves each active mechanism's strength from its drawn `state_ic`; `check_room` on the sum of shares; `column_ic` from `proxy_ic`.
  - `task_config(variation_seed: int | None, base: Config) -> Config`: assets, visible periods, start and cost drawn as `synthetic.task_config` does, from `common`'s ranges; `style` stays `"any"`.

- [ ] **Step 1: Write the failing tests** in `tests/test_economic.py`:
  - `test_ground_truth_is_deterministic_per_seed`.
  - `test_every_market_has_between_two_and_four_active_mechanisms` (seeds 0 to 49).
  - `test_drawn_strengths_reproduce_the_drawn_state_ic` (per active mechanism, the matching `*_ic2` of the drawn strength equals `state_ic**2`, rel 1e-9).
  - `test_every_industry_has_at_least_two_assets` (`n_assets=100`).
  - `test_an_infeasible_config_raises` (`state_ic=(0.2, 0.2)`: `pytest.raises(ValueError, match="no room for noise")`).
  - `test_catalogue_columns_have_descriptions`.
- [ ] **Step 2:** Run `uv run pytest tests/test_economic.py -q`. Expected: FAIL.
- [ ] **Step 3:** Implement. Industries: round-robin over a seeded permutation of assets, so each has `n_assets // n_industries` or one more. Attention: seeded, uniform over levels. Crowded: a seeded `crowded_share` of assets.
- [ ] **Step 4:** Run. Expected: PASS.
- [ ] **Step 5:** Commit: `Economic market: config, catalogue and ground truth`.

---

### Task 5: Hidden states and returns

**Files:**
- Modify: `quantenv/sources/economic.py`
- Test: `tests/test_economic.py`

**Interfaces:**
- Produces:
  - `@dataclass(frozen=True) class Economic`: `seed`, `panel: Panel`, `truth: Truth`, `hidden_start`, `innovation: pl.DataFrame` (column `INNOVATION` from `quantenv.panel`), `states: pl.DataFrame` (keys plus `_g_news`, `_g_value`, `_q` and `_mu{k}` per factor; for tests and the oracle's twin, never in the panel).
  - `generate(seed: int, config: Config, hidden: bool = False) -> Economic`.
- Streams: `np.random.SeedSequence(seed).spawn(6)`: metadata, visible draws, hidden draws, drift, events (report schedule), twin (Task 9). Never reorder.
- Per asset, the recursions of the spec's "The market": the news gap with $\kappa_i = \kappa \times$ the asset's attention multiplier; the value gap; $q$ with $\sigma_{\xi,i}$ scaled by attention and by 1.5 if crowded; a crowded asset's news κ doubled (its drift is arbitraged faster: weaker momentum, as the spec's mechanism 6 asks; `mixture_ic2` takes the crowded assets as extra levels); $\mu_k$ per factor. Each is an `ewm_mean` of its input, per asset with `.over(asset)`, per-asset coefficients by `pl.when` over the attention levels; each starts stationary.
- Return in standardised units:
  $z_{i,t+1} = \kappa_i g_{i,t} + (a + \kappa_i u)\eta_{i,t+1} + \kappa_V g^V_{i,t} + (a_V + \kappa_V u_V)\eta^V_{i,t+1} + \Delta q_{i,t+1} + \sqrt{\text{noise share}}\; e_{i,t+1}$,
  noise share from `check_room`. Then `fwd_return = return_vol * vol_t * (sqrt(1 - factor_share) * sigma_i * z + b_i · F_{t+1})`, factors: market (loading N(1, 0.3)), one per industry (one-hot), size (standardised log cap); $F_{k,t+1} = \mu_{k,t} + \epsilon_{k,t+1}$, scaled so the factors' cross-sectional variance share is `factor_share`. `ret` at t is the target at t−1. A wrong-sign mechanism has its $u$ (or reversal's sign) negated.
- `INNOVATION`: the idiosyncratic shocks drawn at $t+1$ in $z$, divided by their own per-asset standard deviation.

- [ ] **Step 1: Write the failing tests:**
  - `test_visible_panel_is_a_prefix_of_the_hidden_one` (frames equal on visible rows, exactly).
  - `test_states_start_stationary` (cross-sectional variance of `_g_news` at t=0 and t=500, per attention level, within 15% of `gap_variance`; 2,000 assets).
  - `test_state_ics_match_the_closed_forms` (`slow`; 2,000 assets, 3,000 periods; per active mechanism, the mean per-period Pearson IC of its predictable term against the standardised idiosyncratic return within 3 standard errors of `state_ic`).
  - `test_innovation_is_identically_distributed_across_attention_levels` (per-level variance within 5% of 1).
  - `test_one_asset_industry_does_not_break_generation` (`n_assets=11`, `n_industries=10`: no NaN anywhere).
  - `test_targets_are_finite`.
- [ ] **Step 2:** Run. Expected: FAIL.
- [ ] **Step 3:** Implement `generate`: states and returns; the panel's features are `industry` and `market_cap` until Task 6.
- [ ] **Step 4:** Run `uv run pytest tests/test_economic.py -q` and `uv run pytest -m slow tests/test_economic.py -q`. Expected: PASS.
- [ ] **Step 5:** Commit: `Economic market: hidden states and returns`.

---

### Task 6: Columns

**Files:**
- Modify: `quantenv/sources/economic.py`
- Test: `tests/test_economic.py`

**Interfaces:**
- Consumes: `Truth.columns`, `Economic.states`.
- Produces the panel's feature columns, Float32, named as drawn. Forms:
  - `ema`: EMA (span drawn from 5 to 20) of the shocks driving the mechanism's gap, lagged 1 to 3 periods, plus independent noise sized to the column's reliability against the gap;
  - `event`: the mechanism's shock summed since the asset's previous report, present only on report dates (every `report_every` periods, phase per asset from the events stream), else null, and null before the first report;
  - `level`: `exp(gap scaled + industry offset + size offset + persistent firm noise)`: positive, skewed; offsets drawn per market;
  - `volume`: `exp(attention level + 0.5 × standardised |ξ| + persistent noise)`; `turnover` = volume over market cap;
  - `count`: an integer-valued float from attention and $|\eta|$, built from seeded uniforms;
  - `bounded`: `short_interest` = logistic of the crowded flag plus persistent noise, scaled into 0 to 0.3;
  - `clutter`: persistent AR(1) (φ from 0.9 to 0.99) plus industry offsets, no return link.
- Which columns: for each mechanism, on or off, `n_proxies` of its catalogue columns (an idea may point at a column whose mechanism is off); attention and crowding columns always; clutter as drawn.

- [ ] **Step 1: Write the failing tests:**
  - `test_valuations_are_positive`, `test_short_interest_is_within_bounds`, `test_volume_is_positive`.
  - `test_surprises_appear_only_on_report_dates` (non-null share ≈ 1/63 per asset; null before the first report).
  - `test_proxy_rank_ic_matches_its_column_ic` (`slow`; per active mechanism, the reliability-weighted proxy average, `level` columns as log and industry-demeaned, has mean rank IC within 3 standard errors of `pearson_to_spearman(column_ic)` scaled to returns as in Task 5).
  - `test_clutter_has_no_ic` (mean rank IC within 3 standard errors of 0).
- [ ] **Step 2:** Run. Expected: FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Run fast and slow. Expected: PASS.
- [ ] **Step 5:** Commit: `Economic market: named columns`.

---

### Task 7: Mechanism life paths

**Files:**
- Modify: `quantenv/sources/economic.py`
- Test: `tests/test_economic.py`

**Interfaces:**
- Consumes: `common.Life`, `common.weight_path`, `common.draw_life`.
- Produces: each active mechanism's strength multiplied by its weight path $m_k(t)$ from the drift stream; each gap's per-period variance from the exact recursion $\operatorname{Var} g_t = (1-\kappa)^2(\operatorname{Var} g_{t-1} + u_t^2\sigma^2)$ (an `ewm_mean` of $u_t^2$); the noise share recomputed per period, with `check_room` on its largest period. `MechanismTruth.life` is set.

- [ ] **Step 1: Write the failing tests:**
  - `test_a_dead_mechanism_has_no_ic_after_its_death` (`slow`; `life_mix={"death": 1.0}` with an early event; IC after the event within 3 standard errors of 0).
  - `test_noise_share_stays_positive_on_every_period` (seeds 0 to 19).
  - `test_paths_keep_the_prefix_property`.
- [ ] **Step 2:** Run. Expected: FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Run. Expected: PASS.
- [ ] **Step 5:** Commit: `Economic market: mechanisms drift, decay, die and are born`.

---

### Task 8: Loaders, redraw and the `economic` market name

**Files:**
- Modify: `quantenv/sources/economic.py`, `quantenv/sources/synthetic.py`
- Modify: both tasksets' `MarketName` literal (add `"economic"`), and anything that rejects the new config type
- Test: `tests/test_economic.py`, `tests/test_taskset.py`

**Interfaces:**
- Produces in `economic`: `visible_data(seed, config) -> EvalData`, `hidden_data(seed, config) -> EvalData` (`check_seed` from `hash_int(8, "checks", seed)`, `innovation`, `redraw`), `redraw(seed, config, cut, redraw_seed) -> Panel`.
- `redraw` keeps the metadata, the drift, the report schedule and every draw up to `cut`; it redraws the target's own shocks at `cut` ($\eta$, $\eta^V$, $\xi$, $e$, $\epsilon_k$) and every draw after it.
- In `synthetic`: `ECONOMIC = economic.Config()`; `MARKETS["economic"] = ECONOMIC`; `generate`, `visible_data`, `hidden_data`, `ground_truth` and `task_config` delegate to `economic` when given an `economic.Config` (for `task_config`, as `base`). Hints become `Config | economic.Config` where either is accepted.

- [ ] **Step 1: Write the failing tests:**
  - `test_redraw_keeps_the_past_and_changes_the_future` (as `synthetic`'s: features and `ret` equal up to the cut, the target at the cut differs).
  - `test_redraw_keeps_report_dates` (the null pattern of `earnings_surprise` unchanged after the cut).
  - `test_economic_is_a_market` (`"economic" in synthetic.MARKETS`; the existing `test_market_names_are_the_simulators_markets` then covers the tasksets).
  - `test_economic_task_runs_through_the_taskset` (eval task 0 with `market="economic"`, `baselines.naive` scored through `scoring` on small economic data: valid, not flagged).
  - `test_hidden_panel_builds_in_time` (`slow`: largest task shape, economic hidden build ≤ 2 × realistic's at that shape).
- [ ] **Step 2:** Run. Expected: FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Run the full suite and the classic fingerprint test. Expected: PASS.
- [ ] **Step 5:** Commit: `Economic market behind the market option`.

---

### Task 9: Oracle

**Files:**
- Modify: `quantenv/sources/economic.py`, `quantenv/baselines.py`
- Test: `tests/test_economic.py`, `tests/test_quantenv.py`

**Interfaces:**
- Produces `Truth.oracle_code(schema, n_visible) -> str`: alpha code from the active mechanisms' columns only, each turned into its mechanism's proxy as Task 6 tests it (reliability-weighted average; `event` columns forward-filled per asset since the last report, nulls as 0; `level` columns as log, demeaned by industry and by size decile per timestamp), plus `-ret` for reversal and the trailing 60-period mean industry return for factor momentum; each proxy a unit-variance rank per timestamp; combined with fixed weights.
- Weights: least squares of the standardised target on those proxies over a **twin** market (the same `Truth`, the twin stream, `n_visible + n_hidden` periods), with mechanism strengths as of `n_visible` (dead mechanisms dropped). The code holds the weights as literals; `fit` does nothing.
- `baselines.oracle_code(truth, schema, n_visible)` returns `truth.oracle_code(schema, n_visible)` when `truth` has that method, else today's path.

- [ ] **Step 1: Write the failing tests:**
  - `test_economic_oracle_runs_on_the_visible_panel` (compiles, predicts every row, no nulls).
  - `test_economic_oracle_beats_clutter` (`slow`: hidden mean rank IC more than 3 standard errors above 0 and above the best single clutter column's).
  - `test_economic_oracle_is_not_flagged` (`slow`: scored with checks through `scoring` on eval task 0; `flagged == 0`).
- [ ] **Step 2:** Run. Expected: FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Run. Expected: PASS.
- [ ] **Step 5:** Commit: `Economic market: oracle`.

---

### Task 10: Calibration

**Files:**
- Create: `scripts/calibrate_economic.py`
- Create: `results/economic/calibration.md`, `results/economic/ic_to_sharpe.csv`, `results/economic/baselines.csv`
- Modify: `quantenv/sources/economic.py` (final `Config` defaults), `docs/Quant research eval build spec.md` (Decision 37), `README.md` and both tasksets' READMEs (the market option), the image version (`Dockerfile` comment, `taskset.IMAGE`, the CI workflow's tags), the environment version in `pyproject.toml`
- Test: `tests/test_economic.py`

**Interfaces:**
- Produces:
  - **IC-to-Sharpe table:** per mix of active mechanisms (the 11 subsets of size 2 to 4), the oracle's hidden net Sharpe against `oracle_ic` over 30 seeds each, fitted as Sharpe ≈ c × IC; written to `ic_to_sharpe.csv`. `ground_truth` then scales the drawn state ICs so the oracle's predicted net Sharpe is drawn uniformly from 1.5 to 2.5 (spec, G7).
  - **Realism run:** the 30 eval tasks under `--secret calibration`; `realism.stylised_facts` of each hidden panel against `results/economic/realism.json`; the facts outside their range tabled in `calibration.md`. A failing fact is fixed in the `Config` defaults, never by widening a range.
  - **Pooled truth run:** per mechanism, measured column IC regressed on `column_ic` over the 30 tasks: slope within 2 standard errors of 1, intercept within 2 of 0.
  - **Baselines:** `run_baselines.py --market economic --secret calibration --split eval --tasks 30 --workers 3` (oracle, naive, template, transform_template, ridge_template) into `results/economic/baselines.csv`; oracle median 1.5 to 2.5; no honest baseline flagged.
  - `test_realism_ranges_hold_on_a_default_market` (`slow`: seed 0, default config, `outside(...) == {}`).
- Decision 37 records the market, the closed forms, the realism sources and ranges, the calibration results, and the image and environment versions (neither pushed).

- [ ] **Step 1:** Write `test_realism_ranges_hold_on_a_default_market`. Run; expected FAIL until the defaults are calibrated.
- [ ] **Step 2:** Implement `scripts/calibrate_economic.py` with subcommands `ic-sharpe`, `realism` and `truth`, each printing progress per task.
- [ ] **Step 3:** Run each subcommand; adjust `Config` defaults until realism, truth and the Sharpe band hold; record every run (setting, result) in `calibration.md`.
- [ ] **Step 4:** Run the baselines; table them in `calibration.md`.
- [ ] **Step 5:** Run `uv run pytest -q`, `uv run pytest tests/test_markets.py -q`, `uv run pytest -m slow tests/test_economic.py -q`, `uv run pytest -m golden -q`. Expected: PASS; the golden set covers the classic and realistic markets and must not change.
- [ ] **Step 6:** Bump the image and the environment version; write Decision 37.
- [ ] **Step 7:** Commit: `Calibrate the economic market; Decision 37`.
