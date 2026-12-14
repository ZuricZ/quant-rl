"""Tests for the economic market: its universe, catalogue, ground truth,
hidden states and returns."""

import collections
import dataclasses

import numpy as np
import polars as pl
import pytest
from polars.testing import assert_frame_equal

from quantenv.panel import INNOVATION
from quantenv.sources import common, economic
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
    """The column IC that mechanism `m`'s implied state IC gives."""
    if m.name in ("news", "value"):
        return ic.proxy_ic(m.state_ic, m.reliabilities)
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
                assert m.column_ic == pytest.approx(lo + u * (hi - lo), rel=1e-9)
                assert _column_ic(truth, m) == pytest.approx(m.column_ic, rel=1e-9)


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


# Every mechanism on: the state tests need news, value and reversal active.
ALL_ON = dataclasses.replace(CONFIG, active=(4, 4))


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
    assert_frame_equal(visible.panel.frame, full.panel.frame.head(n))
    assert_frame_equal(visible.innovation, full.innovation.head(n))
    assert_frame_equal(visible.states, full.states.head(n))
    assert_frame_equal(visible.factors, full.factors.head(visible.factors.height))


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
    syn = economic.generate(1, config)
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
    # `ret` is null on the first period only: it has no previous one.
    later = pl.col("timestamp") > pl.col("timestamp").min()
    assert syn.panel.frame.filter(later).null_count().sum_horizontal().item() == 0
    for frame in (syn.innovation, syn.states, syn.factors):
        assert frame.null_count().sum_horizontal().item() == 0


def test_targets_are_finite():
    config = dataclasses.replace(CONFIG, n_assets=50, n_visible=300, n_hidden=200)
    for seed in range(5):
        frame = economic.generate(seed, config, hidden=True).panel.frame
        assert frame.get_column("fwd_return").is_finite().all()
        assert frame.get_column("fwd_return").std() > 0
