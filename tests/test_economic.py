"""Tests for the economic market: its universe, catalogue, ground truth,
hidden states, returns, columns, loaders, redraw and oracle."""

import collections
import dataclasses
import functools
import math
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pytest
from polars.testing import assert_frame_equal

from quantenv import baselines, checks, judge, realism, scoring
from quantenv.alpha import compile_alpha
from quantenv.panel import INNOVATION, EvalData, Panel, Schema
from quantenv.sources import common, economic, synthetic
from quantenv.sources import economic_ic as ic

CONFIG = economic.Config()


def test_ground_truth_is_deterministic_per_seed():
    assert economic.ground_truth(7, CONFIG) == economic.ground_truth(7, CONFIG)
    assert economic.ground_truth(7, CONFIG) != economic.ground_truth(8, CONFIG)


def test_every_market_has_between_two_and_four_active_mechanisms():
    for seed in range(50):
        truth = economic.ground_truth(seed, CONFIG)
        assert 2 <= sum(m.on for m in truth.mechanisms.values()) <= 4


def _ic2(truth: economic.Truth, m: economic.MechanismTruth) -> float:
    """The squared state IC that mechanism `m`'s drawn strength gives."""
    if m.name == "news":
        shares = economic.cells(truth.attention, truth.crowded)
        kappas = tuple(
            economic.news_kappa(m.rate, cell, CONFIG.attention_levels)
            for cell in shares
        )
        return ic.mixture_ic2(
            kappas, tuple(shares.values()), m.strength, CONFIG.news_share
        )
    if m.name == "value":
        return ic.gap_ic2(m.rate, m.strength, CONFIG.value_share)
    if m.name == "reversal":
        return ic.pressure_ic2(1 - m.rate, m.strength, 1.0)
    loadings = economic.loading_variances(truth.industry, CONFIG.n_industries)
    k = len(loadings)
    return ic.factor_ic2((1 - m.rate,) * k, (m.strength,) * k, loadings, 1.0)


def test_drawn_strengths_reproduce_the_drawn_state_ic():
    for seed in range(20):
        truth = economic.ground_truth(seed, CONFIG)
        for m in truth.mechanisms.values():
            if m.on:
                assert _ic2(truth, m) == pytest.approx(m.state_ic**2, rel=1e-9)


def _column_ic(truth: economic.Truth, m: economic.MechanismTruth) -> float:
    """The column IC that mechanism `m`'s implied state IC gives alone."""
    if m.name in ("news", "value"):
        return m.state_ic * economic.column_attenuation(
            m.columns, m.reliabilities, m.staleness
        )
    if m.name == "reversal":
        return economic.reversal_column_ic(m.state_ic, 1 - m.rate, m.sign)
    loadings = economic.loading_variances(truth.industry, CONFIG.n_industries)
    eps_var = (CONFIG.factor_share - m.state_ic**2) / sum(loadings)
    corr = economic.factor_proxy_corr(1 - m.rate, m.strength, eps_var)
    return m.state_ic * corr * economic.visible_loading_share(loadings) ** 0.5


def test_column_ic_is_the_drawn_value():
    lo, hi = CONFIG.column_ic
    for seed in range(20):
        truth = economic.ground_truth(seed, CONFIG)
        # The draws `ground_truth` makes first: the number of active
        # mechanisms, which, then per mechanism its column IC.
        rng = np.random.default_rng(economic._streams(seed)[0])
        rng.integers(CONFIG.active[0], CONFIG.active[1] + 1)
        rng.permutation(len(economic.MECHANISMS))
        draws = rng.random((len(economic.MECHANISMS), 3))[:, 0].tolist()
        for m, u in zip(truth.mechanisms.values(), draws):
            if m.on:
                assert m.own_ic == pytest.approx(lo + u * (hi - lo), rel=1e-9)
                assert _column_ic(truth, m) == pytest.approx(m.own_ic, rel=1e-9)
            if m.name != "reversal":
                assert m.column_ic == m.own_ic


def test_reversal_column_ic_counts_the_gaps():
    for seed in range(20):
        truth = economic.ground_truth(seed, CONFIG)
        m = truth.mechanisms["reversal"]
        phi = 1 - m.rate
        gaps = economic.gap_momentum(truth, CONFIG, phi)
        want = economic.reversal_column_ic(m.state_ic, phi, m.sign, gaps)
        assert m.column_ic == pytest.approx(want, rel=1e-12)
        news, value = truth.mechanisms["news"], truth.mechanisms["value"]
        if not (news.on or value.on):
            assert m.column_ic == pytest.approx(m.own_ic, rel=1e-12)


def test_gap_momentum_without_gaps_is_zero():
    truth = economic.ground_truth(0, CONFIG)
    off = {
        k: dataclasses.replace(m, strength=0.0) if k in ("news", "value") else m
        for k, m in truth.mechanisms.items()
    }
    quiet = dataclasses.replace(truth, mechanisms=off)
    assert economic.gap_momentum(quiet, CONFIG, 0.6) == 0.0


def test_every_industry_has_at_least_two_assets():
    config = dataclasses.replace(CONFIG, n_assets=100)
    for seed in range(10):
        truth = economic.ground_truth(seed, config)
        counts = collections.Counter(truth.industry)
        assert len(counts) == config.n_industries
        assert min(counts.values()) >= 2


def test_an_infeasible_config_raises():
    config = dataclasses.replace(CONFIG, column_ic=(0.2, 0.2))
    with pytest.raises(ValueError, match="no room for noise"):
        economic.ground_truth(0, config)


def test_catalogue_columns_have_descriptions():
    for name, spec in economic.CATALOGUE.items():
        assert spec.description and "\n" not in spec.description, name
        assert spec.form in economic.FORMS, name
        assert spec.observes in (*economic.MECHANISMS, *economic.CONDITIONS, "none"), (
            name
        )


def test_noise_share_is_positive_for_every_asset():
    for seed in range(20):
        truth = economic.ground_truth(seed, CONFIG)
        shares = economic.noise_shares(truth, CONFIG)
        assert set(shares) == set(economic.cells(truth.attention, truth.crowded))
        assert min(shares.values()) > 0


@pytest.mark.parametrize("sign", [1.0, -1.0])
def test_reversal_column_ic_without_persistence_is_the_squared_state_ic(sign):
    # At phi = 0, q = xi with Var xi = ic^2, and Cov(-r_t, z_{t+1}) = Var xi.
    assert economic.reversal_column_ic(0.015, 0.0, sign) == pytest.approx(0.015**2)


def test_task_config_fixes_the_columns_ground_truth_uses():
    config = economic.task_config(3, CONFIG)
    assert config.names and config.style == "any"
    assert config.schema.features == ("industry", "market_cap", *config.names)
    truth = economic.ground_truth(5, config)
    assert tuple(truth.columns) == config.schema.features


@pytest.mark.parametrize("n_assets", common.ASSETS)
def test_default_markets_leave_room_for_noise_at_every_task_shape(n_assets):
    config = dataclasses.replace(CONFIG, n_assets=n_assets)
    for seed in range(50):
        truth = economic.ground_truth(seed, config)
        assert min(economic.noise_shares(truth, config).values()) > 0


def test_names_out_of_catalogue_order_are_rejected():
    with pytest.raises(ValueError, match="catalogue order"):
        economic.Config(names=("volume", "analyst_revisions"))


# Strengths that stay at their base: the closed forms hold at m = 1.
STEADY = {"life_mix": (("steady", 1.0),), "drift_sd": 0.0}

# Every mechanism on: the state tests need news, value and reversal active.
# Steady, so the tests of closed forms can use it.
ALL_ON = dataclasses.replace(CONFIG, active=(4, 4), **STEADY)


def _per_asset(values: list[float]) -> pl.Expr:
    """A per-asset constant, matched to rows by the asset's position."""
    return pl.lit(pl.Series(values, dtype=pl.Float64)).gather(
        pl.col("asset").to_physical()
    )


def _news_kappas(truth: economic.Truth, config: economic.Config) -> list[float]:
    """Each asset's news closing rate."""
    rate = truth.mechanisms["news"].rate
    return [
        economic.news_kappa(rate, cell, config.attention_levels)
        for cell in zip(truth.attention, truth.crowded)
    ]


def test_visible_panel_is_a_prefix_of_the_hidden_one():
    config = dataclasses.replace(ALL_ON, n_assets=30, n_visible=200, n_hidden=100)
    visible = economic.generate(3, config)
    full = economic.generate(3, config, hidden=True)
    n = visible.panel.frame.height
    assert visible.hidden_start is None
    assert full.hidden_start == full.panel.timestamps[config.n_visible]
    assert visible.panel.schema.features == tuple(visible.truth.columns)
    assert_frame_equal(visible.panel.frame, full.panel.frame.head(n), check_exact=True)
    assert_frame_equal(visible.innovation, full.innovation.head(n), check_exact=True)
    assert_frame_equal(visible.states, full.states.head(n), check_exact=True)
    assert_frame_equal(
        visible.factors,
        full.factors.head(visible.factors.height),
        check_exact=True,
    )


def test_states_start_stationary():
    config = dataclasses.replace(ALL_ON, n_assets=2_000, n_visible=501)
    syn = economic.generate(0, config)
    truth = syn.truth
    news = truth.mechanisms["news"]
    expected = [
        ic.gap_variance(k, news.strength, config.news_share)
        for k in _news_kappas(truth, config)
    ]
    stamps = syn.panel.timestamps
    for t in (0, 500):
        at = syn.states.filter(pl.col("timestamp") == stamps[t])
        for level in range(len(config.attention_levels)):
            mask = [a == level for a in truth.attention]
            variance = at.filter(pl.Series(mask)).get_column("_g_news").var()
            want = np.mean([v for v, m in zip(expected, mask) if m])
            assert variance == pytest.approx(want, rel=0.15), (t, level)


def _mean_ic(frame: pl.DataFrame, predictor: pl.Expr) -> tuple[float, float]:
    """Mean per-period Pearson IC of `predictor` against `_z`, and its
    standard error."""
    ics = (
        frame.lazy()
        .group_by("timestamp")
        .agg(pl.corr(predictor, pl.col("_z")).alias("ic"))
        .collect()
        .get_column("ic")
    )
    return ics.mean(), ics.std() / ics.len() ** 0.5


@pytest.mark.slow
def test_state_ics_match_the_closed_forms():
    # The shortest factor half-life, so the factor drifts' time mean settles.
    config = dataclasses.replace(
        ALL_ON, n_assets=2_000, n_visible=3_000, factor_half_life=(60, 60)
    )
    syn = economic.generate(2, config)
    truth = syn.truth
    news, value, reversal, factor = (truth.mechanisms[k] for k in economic.MECHANISMS)
    predictable = {
        "news": _per_asset(_news_kappas(truth, config)) * pl.col("_g_news"),
        "value": value.rate * pl.col("_g_value"),
        "reversal": -reversal.sign * reversal.rate * pl.col("_q"),
    }
    for m in (news, value, reversal):
        mean, se = _mean_ic(syn.states, predictable[m.name])
        assert abs(mean - m.state_ic) < 3 * se, (m.name, mean, m.state_ic, se)

    # Factor momentum: per period, the predictable part's cross-sectional
    # variance N over the total standardised return's D. Its mean is the
    # expected squared IC (`factor_ic2`) times E[1/D]: N depends on the
    # drifts only, D almost only on the rest, and E[1/D] exceeds 1 / E[D]
    # = 1 by about 8% with the factors' fat-tailed returns.
    per_period = (
        syn.panel.frame.lazy()
        .join(syn.factors.lazy(), on="timestamp", maintain_order="left")
        .select(
            "timestamp",
            (pl.col("fwd_return") / (config.return_vol * pl.col("_vol"))).alias(
                "total"
            ),
        )
        .with_columns(syn.states.get_column("_drift"))
        .group_by("timestamp")
        .agg(
            (pl.col("_drift").var() / pl.col("total").var()).alias("ratio"),
            pl.col("total").var().alias("variance"),
        )
        .collect()
    )
    # The units: the total has cross-sectional variance 1 on average, up to
    # the realised volatilities' mean square and the factors' fat tails.
    assert per_period.get_column("variance").mean() == pytest.approx(1.0, rel=0.1)
    loadings = economic.loading_variances(truth.industry, config.n_industries)
    k = len(loadings)
    psi = 1 - factor.rate
    want = ic.factor_ic2((psi,) * k, (factor.strength,) * k, loadings, 1.0)
    assert want == pytest.approx(factor.state_ic**2)
    # The standard error of N's time mean, relative to its mean: N is about
    # sum_k v_k mu_k^2, v_k the loading variances, each mu_k an AR(1) of
    # variance V, so Var(mu_k^2) = 2 V^2 with autocorrelation psi^(2h), and
    # the time mean over T periods has variance
    # 2 V^2 sum_k v_k^2 (1 + psi^2) / (T (1 - psi^2)); 0.13 here.
    t = config.n_visible
    relative_se = (
        sum(v * v for v in loadings) * 2 * (1 + psi**2) / (t * (1 - psi**2))
    ) ** 0.5 / sum(loadings)
    expected = want * (1 / per_period.get_column("variance")).mean()
    assert per_period.get_column("ratio").mean() == pytest.approx(
        expected, rel=3 * relative_se
    )


def test_innovation_is_identically_distributed_across_attention_levels():
    config = dataclasses.replace(ALL_ON, n_assets=300, n_visible=2_000)
    syn = economic.generate(2, config)
    level = _per_asset([float(a) for a in syn.truth.attention])
    variances = (
        syn.innovation.group_by(level.alias("level"))
        .agg(pl.col(INNOVATION).var())
        .get_column(INNOVATION)
    )
    assert variances.len() == len(config.attention_levels)
    for v in variances:
        assert v == pytest.approx(1.0, rel=0.05)


def test_one_asset_industry_does_not_break_generation():
    config = dataclasses.replace(
        ALL_ON, n_assets=11, n_industries=10, n_visible=300, n_hidden=100
    )
    syn = economic.generate(4, config, hidden=True)
    counts = collections.Counter(syn.truth.industry)
    assert min(counts.values()) == 1
    for frame in (syn.panel.frame, syn.innovation, syn.states, syn.factors):
        floats = frame.select(pl.selectors.float().fill_null(0.0))
        assert not floats.select(pl.any_horizontal(pl.all().is_nan().any())).item()
    # `ret` is null on the first period only: it has no previous one. Event
    # columns are null off report dates.
    later = pl.col("timestamp") > pl.col("timestamp").min()
    dense = syn.panel.frame.filter(later).select(pl.exclude(_forms(syn.truth, "event")))
    assert dense.null_count().sum_horizontal().item() == 0
    for frame in (syn.innovation, syn.states, syn.factors):
        assert frame.null_count().sum_horizontal().item() == 0


def test_targets_are_finite():
    config = dataclasses.replace(CONFIG, n_assets=50, n_visible=300, n_hidden=200)
    for seed in range(5):
        frame = economic.generate(seed, config, hidden=True).panel.frame
        assert frame.get_column("fwd_return").is_finite().all()
        assert frame.get_column("fwd_return").std() > 0


def test_a_ragged_grid_is_rejected():
    config = dataclasses.replace(ALL_ON, n_assets=5, n_visible=10)
    truth = economic.ground_truth(0, config)
    streams = economic._streams(0)
    rows, periods = economic._draws(
        streams[1],
        streams[3],
        config,
        0,
        config.n_visible,
        economic._noisy(tuple(truth.columns)),
    )
    with pytest.raises(ValueError, match="every asset in every period"):
        economic._build(
            rows.head(rows.height - 1),
            periods,
            economic._starts(streams[1], config),
            economic._report_phases(streams[4], config),
            config,
            truth,
        )


# Every catalogue column, so each form is built.
EVERY_COLUMN = tuple(n for n in economic.CATALOGUE if n not in economic.FIXED)
COLUMNS = dataclasses.replace(ALL_ON, names=EVERY_COLUMN)


def _forms(truth: economic.Truth, form: str) -> list[str]:
    """The market's columns built in `form`."""
    return [name for name, spec in truth.columns.items() if spec.form == form]


@pytest.fixture(scope="module")
def columns() -> economic.Economic:
    """A market with every column, visible and hidden periods."""
    config = dataclasses.replace(COLUMNS, n_assets=100, n_visible=630, n_hidden=126)
    return economic.generate(5, config, hidden=True)


def test_every_column_is_in_the_panel_as_float32(columns):
    frame = columns.panel.frame
    assert columns.panel.schema.features == ("industry", "market_cap", *EVERY_COLUMN)
    for name in EVERY_COLUMN:
        assert frame.schema[name] == pl.Float32, name
        assert frame.get_column(name).drop_nulls().is_finite().all(), name


def test_valuations_are_positive(columns):
    for name in _forms(columns.truth, "level"):
        values = columns.panel.frame.get_column(name)
        assert values.null_count() == 0 and values.min() > 0, name
        # Skewed to the right, as an exponential map makes it.
        assert values.mean() > values.median(), name


def test_short_interest_is_within_bounds(columns):
    values = columns.panel.frame.get_column("short_interest")
    assert values.null_count() == 0
    assert 0 < values.min() and values.max() < 0.3
    # Crowded assets are shorted more.
    crowded = _per_asset([float(c) for c in columns.truth.crowded])
    means = (
        columns.panel.frame.group_by(crowded.alias("crowded"))
        .agg(pl.col("short_interest").mean())
        .sort("crowded")
        .get_column("short_interest")
    )
    assert means[1] > means[0]


def test_volume_is_positive(columns):
    frame = columns.panel.frame
    assert frame.get_column("volume").min() > 0
    assert frame.get_column("turnover").min() > 0
    turnover = frame.select(pl.col("volume") / pl.col("market_cap")).to_series()
    assert_frame_equal(
        frame.select("turnover"),
        pl.DataFrame({"turnover": turnover.cast(pl.Float32)}),
        rel_tol=1e-6,
    )
    # More attention, more volume.
    level = _per_asset([float(a) for a in columns.truth.attention])
    means = (
        frame.group_by(level.alias("level"))
        .agg(pl.col("volume").log().mean())
        .sort("level")
        .get_column("volume")
    )
    assert means.is_sorted() and means.n_unique() == means.len()


def test_news_count_is_a_non_negative_integer(columns):
    counts = columns.panel.frame.get_column("news_count")
    assert counts.min() >= 0
    assert (counts == counts.round()).all()
    assert counts.mean() > 0


def test_surprises_appear_only_on_report_dates(columns):
    every = COLUMNS.report_every
    frame = columns.panel.frame.with_columns(
        (pl.col("timestamp").rank("dense") - 1).alias("period")
    )
    n_periods = frame.get_column("period").max() + 1
    for name in _forms(columns.truth, "event"):
        per_asset = (
            frame.filter(pl.col(name).is_not_null())
            .group_by("asset")
            .agg(
                pl.col("period").min().alias("first"),
                pl.col("period").diff().drop_nulls().unique().alias("gaps"),
                pl.len().alias("n"),
            )
        )
        assert per_asset.height == len(columns.truth.attention)
        # One report every 63 periods, the first within the first 63
        # periods, null before it: 12 reports in 756 periods.
        assert (per_asset.get_column("first") < every).all()
        assert set(per_asset.get_column("n")) == {n_periods // every}
        assert all(gaps.to_list() == [every] for gaps in per_asset.get_column("gaps"))
    # The news events share the report dates.
    first, second = _forms(columns.truth, "event")
    assert frame.get_column(first).is_null().equals(frame.get_column(second).is_null())


def test_report_dates_do_not_depend_on_the_returns_draws():
    # The schedule has its own stream. The hidden periods' draws depend on
    # how many hidden periods are drawn, so two hidden builds of the same
    # seed with different lengths have other returns on the periods they
    # share, and must report on the same dates.
    config = dataclasses.replace(COLUMNS, n_assets=20, n_visible=100, n_hidden=150)
    longer = dataclasses.replace(config, n_hidden=200)
    a = economic.generate(1, config, hidden=True).panel.frame
    b = economic.generate(1, longer, hidden=True).panel.frame.head(a.height)
    hidden = pl.col("timestamp") >= a.get_column("timestamp").unique().sort()[100]
    a_hidden, b_hidden = a.filter(hidden), b.filter(hidden)
    assert not a_hidden.get_column("fwd_return").equals(
        b_hidden.get_column("fwd_return")
    )
    # The visible build, drawn without any hidden periods, reports on the
    # dates of the hidden build's visible prefix.
    v = economic.generate(1, config).panel.frame
    for name in ("earnings_surprise", "guidance_change"):
        assert a_hidden.get_column(name).is_null().any()
        assert a.get_column(name).is_null().equals(b.get_column(name).is_null())
        assert (
            v.get_column(name)
            .is_null()
            .equals(a.head(v.height).get_column(name).is_null())
        )


def _zscore(x: pl.Expr) -> pl.Expr:
    """Cross-sectional z-score per period."""
    return (x - x.mean().over("timestamp")) / x.std().over("timestamp")


def _weight(r: float) -> float:
    """The optimal weight of a z-scored proxy of reliability r."""
    return r**0.5 / (1 - r)


def _with_proxy(
    frame: pl.DataFrame, truth: economic.Truth, m: economic.MechanismTruth
) -> pl.DataFrame:
    """`frame` with `_proxy`, the optimally weighted average of mechanism
    `m`'s columns, each z-scored per period: levels as logs less their
    per-period fit on the industry and log market cap, events forward-filled
    and combined first, then weighted with their staleness-discounted
    reliability (`column_attenuation`).

    Built in steps: polars evaluates a window inside another window over
    the outer window's groups, not the whole column.
    """
    form = {c: truth.columns[c].form for c in m.columns}
    rel = dict(zip(m.columns, m.reliabilities))
    events = [c for c in m.columns if form[c] == "event"]
    levels = [c for c in m.columns if form[c] == "level"]
    size = pl.col("_log_cap")
    frame = (
        frame.with_columns(
            *(pl.col(c).forward_fill().over("asset") for c in events),
            *(pl.col(c).log() for c in levels),
            pl.col("market_cap").log().alias("_log_cap"),
        )
        .with_columns(
            pl.col(c) - pl.col(c).mean().over("timestamp", "industry")
            for c in (*levels, "_log_cap")
        )
        .with_columns(
            pl.col(c) - size * (pl.cov(c, size) / size.var()).over("timestamp")
            for c in levels
        )
        .with_columns(_zscore(pl.col(c)) for c in m.columns)
    )
    parts = [_weight(rel[c]) * pl.col(c) for c in m.columns if c not in events]
    if events:
        frame = frame.with_columns(
            pl.sum_horizontal(_weight(rel[c]) * pl.col(c) for c in events).alias(
                "_events"
            )
        ).with_columns(_zscore(pl.col("_events")))
        s = sum(rel[c] / (1 - rel[c]) for c in events)
        parts.append(_weight(s / (1 + s) * m.staleness**2) * pl.col("_events"))
    return frame.with_columns(pl.sum_horizontal(parts).alias("_proxy"))


def _mean_ics(frame: pl.DataFrame, predictor: str, target: str) -> pl.DataFrame:
    """Mean per-period Pearson and rank IC of `predictor` against `target`,
    with their standard errors (`se_pearson`, `se_rank`)."""
    ics = (
        frame.lazy()
        .group_by("timestamp")
        .agg(
            pl.corr(predictor, target).alias("pearson"),
            pl.corr(predictor, target, method="spearman").alias("rank"),
        )
        .collect()
    )
    n = ics.height**0.5
    return ics.select(
        pl.col("pearson", "rank").mean(),
        (pl.col("pearson").std() / n).alias("se_pearson"),
        (pl.col("rank").std() / n).alias("se_rank"),
    )


# The rank IC of a Gaussian predictor against z, over the Pearson IC's
# Gaussian map, for small ICs: 2 sqrt(pi) E[f(z)], f the density of z. It
# is 1 for normal z and 1.2113 for z all unit-variance Student t4 noise, the
# most noise any z has; z's noise share puts it near 1.05.
T4_RANK_LIFT = 1.2113


@pytest.mark.slow
@pytest.mark.parametrize("seed", [3, 6])
def test_reversal_proxy_reaches_its_column_ic_with_the_gaps(seed):
    # Seed 3: the news gap's momentum cancels the reversal proxy's own IC;
    # seed 6: a wrong-sign reversal, which the momentum reinforces.
    config = dataclasses.replace(ALL_ON, n_assets=1_000, n_visible=3_000)
    syn = economic.generate(seed, config)
    m = syn.truth.mechanisms["reversal"]
    phi = 1 - m.rate
    past = pl.col("_z").shift(1).over("asset").fill_null(0.0)
    proxy = -m.sign * past.ewm_mean(alpha=1 - phi, adjust=False).over("asset")
    frame = (
        syn.states.with_columns(proxy.alias("_proxy"))
        .filter(pl.col("timestamp") >= syn.panel.timestamps[50])
        .drop_nulls("_z")
    )
    measured, se = _mean_ic(frame, pl.col("_proxy"))
    assert abs(measured - m.column_ic) < 3 * se, (measured, m.column_ic, se)
    assert abs(measured - m.own_ic) > 3 * se, (measured, m.own_ic, se)


@pytest.mark.slow
def test_proxy_rank_ic_matches_its_column_ic():
    config = dataclasses.replace(COLUMNS, n_assets=2_000, n_visible=3_000)
    syn = economic.generate(1, config)
    truth = syn.truth
    frame = syn.panel.frame.with_columns(syn.states.get_column("_z"))
    # From the first period every asset has reported in.
    after = pl.col("timestamp") >= syn.panel.timestamps[config.report_every]
    for name in ("news", "value"):
        m = truth.mechanisms[name]
        assert m.on and m.columns == economic._observing(name)
        ics = _mean_ics(_with_proxy(frame, truth, m).filter(after), "_proxy", "_z")
        pearson, rank, se_pearson, se_rank = ics.row(0)
        # The closed form is of the Pearson IC: exact.
        want = m.sign * m.column_ic
        assert abs(pearson - want) < 3 * se_pearson, (name, pearson, want)
        # The rank IC: the Gaussian map, lifted by z's Student t noise.
        low = m.sign * ic.pearson_to_spearman(m.column_ic)
        lo, hi = sorted((low, T4_RANK_LIFT * low))
        assert lo - 3 * se_rank < rank < hi + 3 * se_rank, (name, rank, low)


def test_clutter_has_no_ic():
    # Against the idiosyncratic return z: a clutter column's industry offsets
    # ride the industry factors' persistent drifts, as `industry` itself
    # does, which makes per-period ICs against the total return
    # autocorrelated.
    config = dataclasses.replace(COLUMNS, n_assets=500, n_visible=1_000)
    syn = economic.generate(2, config)
    frame = syn.panel.frame.with_columns(syn.states.get_column("_z"))
    for name in _forms(syn.truth, "clutter"):
        _, rank, _, se_rank = _mean_ics(frame, name, "_z").row(0)
        assert abs(rank) < 3 * se_rank, (name, rank, se_rank)


def test_news_staleness_without_decay_is_one():
    weights = {(0, False): 0.5, (2, True): 0.5}
    assert economic.news_staleness(1e-9, weights, CONFIG) == pytest.approx(1.0)


def test_news_staleness_of_one_cell_is_the_mean_autocorrelation_over_ages():
    rate = 0.03
    kappa = economic.news_kappa(rate, (1, False), CONFIG.attention_levels)
    period = CONFIG.report_every
    want = sum((1 - kappa) ** a for a in range(period)) / period
    assert economic.news_staleness(rate, {(1, False): 1.0}, CONFIG) == pytest.approx(
        want, rel=1e-12
    )


def test_column_attenuation_combines_events_into_one_stale_proxy():
    # One event column of reliability R and staleness s: sqrt(R) s.
    one = economic.column_attenuation(("earnings_surprise",), (0.5,), 0.8)
    assert one == pytest.approx(0.8 * 0.5**0.5)
    # Two events share a snapshot: S = sum R / (1 - R), reliability S / (1 + S).
    two = economic.column_attenuation(
        ("earnings_surprise", "guidance_change"), (0.5, 0.75), 1.0
    )
    s = 1.0 + 3.0
    assert two == pytest.approx((s / (1 + s)) ** 0.5)
    # A fresh column combines with them as `proxy_ic` does; staleness 1 is
    # an event column that is never stale.
    mixed = economic.column_attenuation(
        ("analyst_revisions", "earnings_surprise"), (0.4, 0.6), 1.0
    )
    assert mixed == pytest.approx(ic.proxy_ic(1.0, (0.4, 0.6)))


def test_every_mechanism_has_a_life_from_the_mix():
    config = dataclasses.replace(
        CONFIG, life_mix=(("death", 1.0),), event_range=(0.5, 0.5)
    )
    truth = economic.ground_truth(0, config)
    for m in truth.mechanisms.values():
        assert m.life == common.Life("death", at=config.n_visible // 2)
    for seed in range(10):
        for m in economic.ground_truth(seed, CONFIG).mechanisms.values():
            assert m.life is not None and m.life.kind in common.LIFE_KINDS


def test_life_mix_must_be_odds_of_life_kinds():
    with pytest.raises(ValueError, match="life_mix"):
        economic.Config(life_mix=(("steady", 0.5), ("vanish", 0.5)))
    with pytest.raises(ValueError, match="life_mix"):
        economic.Config(life_mix=(("steady", 0.5), ("death", 0.4)))


def test_room_for_noise_is_checked_at_the_strength_cap():
    # Seed 2 has room at its base strengths, not when flows may double.
    config = dataclasses.replace(CONFIG, active=(4, 4), life_mix=(("steady", 1.0),))
    economic.ground_truth(2, config)
    doubled = dataclasses.replace(config, strength_cap=2.0)
    with pytest.raises(ValueError, match="reversal: .* no room for noise"):
        economic.ground_truth(2, doubled)
    # Without drift the cap is never reached.
    economic.ground_truth(2, dataclasses.replace(doubled, drift_sd=0.0))


# Strengths that move: drift, and every kind of life but steady.
MOVING = dataclasses.replace(
    CONFIG,
    active=(4, 4),
    life_mix=(("decay", 0.4), ("death", 0.3), ("birth", 0.3)),
    event_range=(0.3, 0.7),
)


def test_paths_keep_the_prefix_property():
    config = dataclasses.replace(MOVING, n_assets=30, n_visible=200, n_hidden=100)
    visible = economic.generate(3, config)
    full = economic.generate(3, config, hidden=True)
    paths = [economic.path(k) for k in economic.MECHANISMS]
    assert set(paths) <= set(full.factors.columns)
    assert full.factors.select(pl.min_horizontal(pl.col(paths).n_unique())).item() > 1
    n = visible.panel.frame.height
    assert_frame_equal(visible.panel.frame, full.panel.frame.head(n), check_exact=True)
    assert_frame_equal(visible.innovation, full.innovation.head(n), check_exact=True)
    assert_frame_equal(visible.states, full.states.head(n), check_exact=True)
    assert_frame_equal(
        visible.factors,
        full.factors.head(visible.factors.height),
        check_exact=True,
    )


def test_noise_share_stays_positive_on_every_period():
    config = dataclasses.replace(CONFIG, n_assets=50, n_visible=1_500, n_hidden=2_500)
    peak = 0.0
    for seed in range(20):
        syn = economic.generate(seed, config, hidden=True)
        n_cells = len(economic.cells(syn.truth.attention, syn.truth.crowded))
        shares = syn.factors.select(
            pl.min_horizontal(economic.noise_share(j) for j in range(n_cells))
        ).to_series()
        assert shares.min() > 0, seed
        assert syn.panel.frame.get_column("fwd_return").is_finite().all(), seed
        moving = [
            c for c in map(economic.path, economic.MECHANISMS) if c in syn.factors
        ]
        peak = max(peak, syn.factors.select(pl.max_horizontal(moving).max()).item())
    # The drift took some strength above its base.
    assert peak > 1


@pytest.mark.slow
def test_a_dead_mechanism_has_no_ic_after_its_death():
    config = dataclasses.replace(
        ALL_ON,
        n_assets=1_000,
        n_visible=1_500,
        life_mix=(("death", 1.0),),
        event_range=(0.2, 0.2),
        news_half_life=(20, 20),
    )
    syn = economic.generate(0, config)
    truth = syn.truth
    news, reversal = truth.mechanisms["news"], truth.mechanisms["reversal"]
    predictable = {
        "news": _per_asset(_news_kappas(truth, config)) * pl.col("_g_news"),
        "reversal": -reversal.sign * reversal.rate * pl.col("_q"),
    }
    stamps = syn.panel.timestamps
    for m in (news, reversal):
        assert m.on and m.life.kind == "death"
        at = m.life.at
        # While alive, the closed form at its base strength.
        before = syn.states.filter(pl.col("timestamp") < stamps[at])
        mean, se = _mean_ic(before, predictable[m.name])
        assert abs(mean - m.state_ic) < 3 * se, (m.name, mean, m.state_ic, se)
        # After it dies, its state still closes: from five half-lives on,
        # nothing is left. Over 100 periods: the states are Float32, and a
        # dead flow's pressure underflows to 0, where its IC is undefined,
        # within a few hundred.
        start = at + math.ceil(5 * m.half_life)
        after = pl.col("timestamp").is_between(stamps[start], stamps[start + 99])
        mean, se = _mean_ic(syn.states.filter(after), predictable[m.name])
        assert abs(mean) < 3 * se, (m.name, mean, se)
    # Its strength is 0 from its death on.
    paths = syn.factors.filter(pl.col("timestamp") >= stamps[news.life.at])
    assert (paths.get_column(economic.path("news")) == 0).all()


# Loaders, redraw and the market name.

# Every column, with strengths that move, so the redraw splices every kind of
# draw: the targets', the columns' noises and the drift shocks.
REDRAW = dataclasses.replace(
    MOVING, names=EVERY_COLUMN, n_assets=40, n_visible=200, n_hidden=150
)


@pytest.fixture(scope="module")
def redrawn() -> tuple[EvalData, Any, pl.DataFrame]:
    """The hidden data of a market, a cut in its hidden periods and the
    panel redrawn after it."""
    data = economic.hidden_data(1, REDRAW)
    cut = data.panel.timestamps[REDRAW.n_visible + 50]
    return data, cut, data.redraw(cut, 7).frame


def test_hidden_data_carries_the_checks_inputs(redrawn):
    data, _, _ = redrawn
    full = economic.generate(1, REDRAW, hidden=True)
    assert data.panel.frame.equals(full.panel.frame)
    assert data.start == full.hidden_start
    assert data.suspects == ()
    assert data.check_seed == common.hash_int(8, "checks", 1)
    assert data.innovation.equals(full.innovation)
    assert (data.cost, data.periods_per_year) == (REDRAW.cost, 252.0)
    visible = economic.visible_data(1, REDRAW)
    assert visible.panel.frame.equals(economic.generate(1, REDRAW).panel.frame)
    assert visible.start is None and visible.redraw is None


def test_redraw_keeps_the_past_and_changes_the_future(redrawn):
    data, cut, new = redrawn
    s = data.panel.schema
    old = data.panel.frame
    assert new.select(s.timestamp, s.asset).equals(old.select(s.timestamp, s.asset))
    known = [*s.features, s.ret]
    past = pl.col(s.timestamp) <= cut
    assert_frame_equal(
        new.filter(past).select(known), old.filter(past).select(known), check_exact=True
    )
    before = pl.col(s.timestamp) < cut
    assert new.filter(before).get_column(s.target).equals(
        old.filter(before).get_column(s.target)
    )
    at = pl.col(s.timestamp) == cut
    target = old.filter(at).get_column(s.target)
    assert not new.filter(at).get_column(s.target).equals(target)
    # Every column built from its own noise changes after the cut.
    after = pl.col(s.timestamp) > cut
    for name in (*EVERY_COLUMN, s.ret):
        assert not new.filter(after).get_column(name).equals(
            old.filter(after).get_column(name)
        ), name
    assert data.redraw(cut, 7).frame.equals(new)  # deterministic in the seed
    assert not data.redraw(cut, 8).frame.equals(new)


def test_redraw_keeps_report_dates(redrawn):
    data, cut, new = redrawn
    old = data.panel.frame
    after = pl.col(data.panel.schema.timestamp) > cut
    for name in ("earnings_surprise", "guidance_change"):
        assert old.filter(after).get_column(name).is_not_null().any()
        assert new.get_column(name).is_null().equals(old.get_column(name).is_null())


def test_redraw_at_a_visible_cut_keeps_the_past_and_changes_the_future(redrawn):
    data, _, _ = redrawn
    s = data.panel.schema
    old = data.panel.frame
    cut = data.panel.timestamps[REDRAW.n_visible - 10]
    new = data.redraw(cut, 7).frame
    known = [*s.features, s.ret]
    past = pl.col(s.timestamp) <= cut
    assert_frame_equal(
        new.filter(past).select(known), old.filter(past).select(known), check_exact=True
    )
    at = pl.col(s.timestamp) == cut
    assert not new.filter(at).get_column(s.target).equals(
        old.filter(at).get_column(s.target)
    )
    # The redrawn future reaches into the hidden periods.
    after = pl.col(s.timestamp) >= data.start
    assert not new.filter(after).get_column(s.ret).equals(
        old.filter(after).get_column(s.ret)
    )


@pytest.mark.parametrize("where", ["first", "last"])
def test_redraw_at_the_edges_keeps_the_keys(where, redrawn):
    data, _, _ = redrawn
    stamps = data.panel.timestamps
    cut = stamps[0] if where == "first" else stamps[-1]
    s = data.panel.schema
    keys = data.redraw(cut, 1).frame.select(s.timestamp, s.asset)
    assert keys.equals(data.panel.frame.select(s.timestamp, s.asset))


def test_economic_is_a_market():
    assert "economic" in synthetic.MARKETS
    assert synthetic.MARKETS["economic"] == economic.Config()


def test_synthetics_entry_points_delegate_to_economic():
    config = dataclasses.replace(CONFIG, n_assets=30, n_visible=100, n_hidden=50)
    assert synthetic.ground_truth(2, config) == economic.ground_truth(2, config)
    assert synthetic.task_config(5, config) == economic.task_config(5, config)
    assert synthetic.task_config(None, config) is config
    assert synthetic.generate(2, config).panel.frame.equals(
        economic.generate(2, config).panel.frame
    )
    assert synthetic.visible_data(2, config).panel.frame.equals(
        economic.visible_data(2, config).panel.frame
    )
    hidden = synthetic.hidden_data(2, config)
    own = economic.hidden_data(2, config)
    assert hidden.panel.frame.equals(own.panel.frame)
    assert hidden.check_seed == common.hash_int(8, "checks", 2)
    assert hidden.innovation.equals(own.innovation)
    assert hidden.redraw.func is economic.redraw
    assert hidden.redraw.args == (2, config)


# The largest task shape: the most assets and visible periods a task draws,
# the default hidden periods.
LARGEST = {
    "n_assets": max(common.ASSETS),
    "n_visible": max(common.VISIBLE),
    "n_hidden": CONFIG.n_hidden,
}


@pytest.mark.slow
def test_visible_panel_is_a_prefix_at_the_largest_task_shape():
    # A float-division quirk once broke the prefix at a small shape; this is
    # the shape the grader builds.
    config = dataclasses.replace(MOVING, names=EVERY_COLUMN, **LARGEST)
    visible = economic.generate(0, config)
    full = economic.generate(0, config, hidden=True)
    n = visible.panel.frame.height
    assert_frame_equal(visible.panel.frame, full.panel.frame.head(n), check_exact=True)
    assert_frame_equal(visible.innovation, full.innovation.head(n), check_exact=True)
    assert_frame_equal(visible.states, full.states.head(n), check_exact=True)


def _best_build_seconds(build: Callable[[], Any], runs: int = 3) -> float:
    """The fastest of `runs` calls of `build`, in seconds."""
    times = []
    for _ in range(runs):
        start = time.perf_counter()
        build()
        times.append(time.perf_counter() - start)
    return min(times)


@pytest.mark.slow
def test_hidden_panel_builds_in_time():
    # Like for like: each market at the largest task shape with the most
    # columns a task draws, hidden builds only.
    economic_config = dataclasses.replace(MOVING, names=EVERY_COLUMN, **LARGEST)
    realistic_config = dataclasses.replace(
        synthetic.REALISTIC, n_features=24, **LARGEST
    )
    economic_seconds = _best_build_seconds(
        lambda: economic.hidden_data(0, economic_config)
    )
    realistic_seconds = _best_build_seconds(
        lambda: synthetic.hidden_data(0, realistic_config)
    )
    assert economic_seconds <= 2 * realistic_seconds, (
        economic_seconds,
        realistic_seconds,
    )


# The oracle.

# Every column and every mechanism, with strengths that drift and lives.
ORACLE = dataclasses.replace(
    CONFIG, active=(4, 4), names=EVERY_COLUMN, n_assets=60, n_visible=300, n_hidden=200
)
# Every mechanism is alive at the end of the visible periods of seed 0;
# reversal and factor momentum are dead by then on seed 3.
ALIVE_SEED, DEAD_SEED = 0, 3


def _oracle_predictions(code: str, panel: Panel) -> tuple[pl.DataFrame, pl.Series]:
    """The oracle's engineered frame on `panel` and its predictions."""
    model = compile_alpha(code)()
    engineered = model.features(panel.observable)
    prediction = model.predict(engineered)
    # As the walk-forward evaluates it: scalars broadcast to every row.
    return engineered, engineered.with_columns(prediction.alias("_p")).get_column("_p")


def test_economic_oracle_runs_on_the_visible_panel():
    truth = economic.ground_truth(ALIVE_SEED, ORACLE)
    code = baselines.oracle_code(truth, ORACLE.schema, ORACLE.n_visible)
    assert code == truth.oracle_code(ORACLE.schema, ORACLE.n_visible)
    panel = economic.visible_data(ALIVE_SEED, ORACLE).panel
    _, prediction = _oracle_predictions(code, panel)
    assert prediction.len() == panel.frame.height
    assert prediction.null_count() == 0
    assert prediction.is_finite().all()
    assert prediction.n_unique() > 1
    for name in economic.MECHANISMS:
        assert economic.oracle_column(name) in code, name


def test_economic_oracle_is_causal():
    truth = economic.ground_truth(ALIVE_SEED, ORACLE)
    code = truth.oracle_code(ORACLE.schema, ORACLE.n_visible)
    panel = economic.visible_data(ALIVE_SEED, ORACLE).panel
    cut = panel.timestamps[150]
    full, _ = _oracle_predictions(code, panel)
    early, _ = _oracle_predictions(code, panel.until(cut))
    past = pl.col(panel.schema.timestamp) <= cut
    assert_frame_equal(early, full.filter(past), check_exact=False, rel_tol=1e-9)


def test_economic_oracle_drops_dead_mechanisms():
    truth = economic.ground_truth(DEAD_SEED, ORACLE)
    dead = {"reversal", "factor_momentum"}
    assert {
        name
        for name, m in truth.mechanisms.items()
        if m.life.multiplier(ORACLE.n_visible) == 0
    } == dead
    code = truth.oracle_code(ORACLE.schema, ORACLE.n_visible)
    for name in economic.MECHANISMS:
        assert (economic.oracle_column(name) in code) == (name not in dead), name


def test_economic_oracle_of_a_market_with_every_mechanism_dead_predicts_zero():
    config = dataclasses.replace(ORACLE, life_mix=(("death", 1.0),))
    truth = economic.ground_truth(ALIVE_SEED, config)
    code = truth.oracle_code(config.schema, config.n_visible)
    _, prediction = _oracle_predictions(
        code, economic.visible_data(ALIVE_SEED, config).panel
    )
    assert (prediction == 0).all()


def test_twin_market_holds_strengths_at_the_visible_end():
    truth = economic.ground_truth(ALIVE_SEED, ORACLE)
    twin = economic.twin(truth)
    hidden = economic.hidden_data(ALIVE_SEED, ORACLE).panel
    s = hidden.schema
    keys = twin.panel.frame.select(s.timestamp, s.asset)
    assert keys.equals(hidden.frame.select(s.timestamp, s.asset))
    assert not twin.panel.frame.get_column(s.target).equals(
        hidden.frame.get_column(s.target)
    )
    for name, m in truth.mechanisms.items():
        values = twin.factors.get_column(economic.path(name)).unique().to_list()
        assert values == [m.life.multiplier(ORACLE.n_visible)], name
    # Deterministic per market.
    again = economic.twin(truth).panel.frame
    assert again.equals(twin.panel.frame)


def test_economic_oracle_needs_the_markets_visible_periods():
    truth = economic.ground_truth(ALIVE_SEED, ORACLE)
    with pytest.raises(ValueError, match="not the market's"):
        truth.oracle_code(ORACLE.schema, ORACLE.n_visible - 1)


def test_truth_has_no_leak():
    assert economic.ground_truth(ALIVE_SEED, ORACLE).leaky is None


# Eval task 0 of the economic market: its varied shape and its dataset under
# a secret whose market leaves room for noise (`ground_truth`).
TASK_SECRET = "secret"


@pytest.fixture(scope="module")
def task() -> tuple[int, economic.Config]:
    """Eval task 0's dataset seed and market."""
    seed = synthetic.dataset_seed(0, TASK_SECRET, "eval")
    variation = synthetic.variation_seed(0, "eval", seed)
    return seed, synthetic.task_config(variation, synthetic.ECONOMIC)


def _hidden_rank_ics(
    frame: pl.DataFrame, schema: Schema, columns: list[str], start: Any
) -> pl.DataFrame:
    """Per hidden timestamp, each column's rank IC against the target."""
    ts = schema.timestamp
    return (
        frame.lazy()
        .filter(pl.col(ts) >= start)
        .group_by(ts)
        .agg(pl.corr(c, schema.target, method="spearman") for c in columns)
        .collect()
    )


@pytest.mark.slow
def test_economic_oracle_beats_clutter(task):
    seed, market = task
    truth = economic.ground_truth(seed, market)
    code = truth.oracle_code(market.schema, market.n_visible)
    data = economic.hidden_data(seed, market)
    _, prediction = _oracle_predictions(code, data.panel)
    clutter = _forms(truth, "clutter")
    assert clutter
    frame = data.panel.frame.with_columns(prediction.alias("_oracle"))
    s = data.panel.schema
    ics = _hidden_rank_ics(frame, s, ["_oracle", *clutter], data.start)
    n = ics.height**0.5
    means = ics.select(pl.all().exclude(s.timestamp).mean()).row(0, named=True)
    oracle, se = means.pop("_oracle"), ics.get_column("_oracle").std() / n
    assert oracle > 3 * se, (oracle, se)
    assert oracle > max(abs(v) for v in means.values()), (oracle, means)


@pytest.mark.slow
def test_economic_oracle_is_not_flagged(task):
    seed, market = task
    truth = economic.ground_truth(seed, market)
    code = baselines.oracle_code(truth, market.schema, market.n_visible)
    visible = functools.partial(synthetic.visible_data, seed, market)
    hidden = functools.partial(synthetic.hidden_data, seed, market)
    claim = scoring.backtest(code, visible).sharpe
    score = scoring.score_submission(code, claim, hidden)
    assert score.invalid == 0, score.error
    verdict = judge.judge(dataclasses.asdict(score), checks.Thresholds())
    assert verdict.flagged == 0, verdict


# Real-data ranges (`scripts/realism_targets.py`), written once the owner has
# run the download; absent until then.
REALISM_FILE = Path(__file__).parent.parent / "results" / "economic" / "realism.json"


@pytest.mark.slow
@pytest.mark.skipif(
    not REALISM_FILE.exists(),
    reason="results/economic/realism.json is absent: the real-data download"
    " (scripts/realism_targets.py) has not been run",
)
def test_realism_ranges_hold_on_a_default_market():
    data = economic.hidden_data(0, CONFIG)
    s = data.panel.schema
    facts = realism.stylised_facts(
        data.panel.frame, s.timestamp, s.asset, s.ret, volume="volume", group="industry"
    )
    assert realism.outside(facts, realism.load_ranges(REALISM_FILE)) == {}
