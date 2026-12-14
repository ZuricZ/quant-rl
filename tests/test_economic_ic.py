"""Tests for the closed-form ICs of the economic market."""

import math

import pytest

from quantenv.sources import economic_ic as ic


def test_gap_ic_matches_the_worked_example():
    assert ic.gap_ic2(0.02, 0.15, 0.4) ** 0.5 == pytest.approx(0.0093, abs=1e-4)


def test_small_kappa_approximation():
    kappa, u, s = 1e-3, 0.15, 0.4
    assert ic.gap_ic2(kappa, u, s) / (kappa / 2 * u**2 * s) == pytest.approx(1, rel=2e-3)


def test_gap_variance_matches_the_recursion_fixed_point():
    kappa, u, var = 0.1, 0.3, 0.5
    g = ic.gap_variance(kappa, u, var)
    assert g == pytest.approx((1 - kappa) ** 2 * (g + u**2 * var))


@pytest.mark.parametrize("target", [-0.015, -0.005, 0.005, 0.015])
@pytest.mark.parametrize("kappa", [0.01, 0.1])
def test_solve_underreaction_round_trips(target, kappa):
    u = ic.solve_underreaction(target, kappa, 0.4)
    assert math.copysign(1, u) == math.copysign(1, target)
    assert ic.gap_ic2(kappa, u, 0.4) == pytest.approx(target**2)


def test_solve_underreaction_of_zero_is_zero():
    assert ic.solve_underreaction(0.0, 0.1, 0.4) == 0.0


@pytest.mark.parametrize("target", [0.005, -0.02, 0.05])
def test_solve_pressure_round_trips(target):
    phi, other = 0.6, 0.7
    x = ic.solve_pressure(target, phi, other)
    assert x > 0
    return_var = other + 2 * x / (1 + phi)
    assert ic.pressure_ic2(phi, x, return_var) == pytest.approx(target**2)


def test_solve_pressure_refuses_an_impossible_ic():
    # ic^2 >= (1 - phi) / 2 leaves no positive solution.
    with pytest.raises(ValueError, match="denominator"):
        ic.solve_pressure(0.5, 0.6, 0.7)
    with pytest.raises(ValueError, match="other_var"):
        ic.solve_pressure(0.01, 0.6, 0.0)


def test_mixture_with_one_level_equals_gap_ic2():
    assert ic.mixture_ic2((0.05,), (1.0,), 0.2, 0.3) == pytest.approx(ic.gap_ic2(0.05, 0.2, 0.3))


def test_mixture_averages_over_levels_and_checks_weights():
    got = ic.mixture_ic2((0.02, 0.1), (0.25, 0.75), 0.2, 0.3)
    want = 0.25 * ic.gap_ic2(0.02, 0.2, 0.3) + 0.75 * ic.gap_ic2(0.1, 0.2, 0.3)
    assert got == pytest.approx(want)
    with pytest.raises(ValueError, match="weights"):
        ic.mixture_ic2((0.02, 0.1), (0.5, 0.6), 0.2, 0.3)


def test_horizon_decay():
    assert ic.horizon_decay(0.1, 3) == pytest.approx(0.9**3)
    assert ic.horizon_decay(0.1, 0) == 1.0


def test_pearson_to_spearman():
    assert ic.pearson_to_spearman(0.0) == 0.0
    assert ic.pearson_to_spearman(0.1) == pytest.approx(0.0955, abs=1e-4)


def test_proxy_ic_of_a_perfect_proxy_is_the_state_ic():
    assert ic.proxy_ic(0.03, (1 - 1e-12,)) == pytest.approx(0.03)


def test_proxy_ic_of_two_equal_proxies():
    assert ic.proxy_ic(0.03, (0.5, 0.5)) == pytest.approx(math.sqrt(2 / 3) * 0.03)


def test_factor_ic2_is_the_trace_over_return_variance():
    got = ic.factor_ic2((0.5, 0.0), (0.75, 1.0), (0.2, 0.1), 2.0)
    assert got == pytest.approx((1.0 * 0.2 + 1.0 * 0.1) / 2.0)


def test_check_room_returns_what_is_left():
    assert ic.check_room("shares", 0.75) == pytest.approx(0.25)


def test_check_room_raises_naming_the_parameter():
    with pytest.raises(ValueError, match=r"news_share: shares sum to 1\.0500, leaving no room"):
        ic.check_room("news_share", 1.05)


@pytest.mark.parametrize(
    "call",
    [
        lambda: ic.gap_ic2(0.0, 0.1, 0.4),
        lambda: ic.gap_ic2(1.0, 0.1, 0.4),
        lambda: ic.gap_ic2(0.1, 0.1, 1.5),
        lambda: ic.pressure_ic2(1.0, 0.1, 1.0),
        lambda: ic.proxy_ic(0.1, (1.0,)),
        lambda: ic.horizon_decay(0.1, -1),
    ],
)
def test_domain_errors(call):
    with pytest.raises(ValueError):
        call()
