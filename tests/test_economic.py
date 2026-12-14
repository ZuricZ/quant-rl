"""Tests for the economic market: its universe, catalogue and ground truth."""

import collections
import dataclasses

import numpy as np
import pytest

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
