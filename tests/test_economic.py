"""Tests for the economic market: its universe, catalogue and ground truth."""

import collections
import dataclasses

import pytest

from quantenv.sources import economic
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


def test_every_industry_has_at_least_two_assets():
    config = dataclasses.replace(CONFIG, n_assets=100)
    for seed in range(10):
        truth = economic.ground_truth(seed, config)
        counts = collections.Counter(truth.industry)
        assert len(counts) == config.n_industries
        assert min(counts.values()) >= 2


def test_an_infeasible_config_raises():
    config = dataclasses.replace(CONFIG, state_ic=(0.2, 0.2))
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
