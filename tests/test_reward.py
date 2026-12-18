"""The reward rule: a pure function of the raw score, applied on the host."""

import dataclasses
import math

import pytest

from quantenv import checks, metrics, reward, scoring

PERFORMANCE = metrics.Performance(
    periods=1000,
    ic=0.02,
    ic_se=0.003,
    sharpe=1.4,
    sharpe_se=0.5,
    robust_sharpe=1.3,
    gross_sharpe=2.0,
    turnover=0.4,
    years=3,
    year_sharpe_min=-0.5,
    year_sharpe_median=1.2,
    year_sharpe_max=3.0,
    max_drawdown=0.1,
)


THRESHOLDS = checks.Thresholds()
# Evidence of the exact checks that did not fire, and of checks that did.
EXACT = {
    "counterfactual": {"changed_0": 0.0, "forgiven_0": 0.0, "compared_0": 100.0},
    "innovation": {"dense_z_1": 0.1, "tail_p_1": 0.5},
}
LOOKAHEAD = {"lookahead": {"changed_0": 3.0, "forgiven_0": 0.0, "compared_0": 100.0}}
PROFILE = {
    "implausible_ic": {"ic_2": 0.5},
    "smooth_decay": {"z_3": 9.0, "share_3": 1.0, "fit_z_3": 9.0},
    "memory_decay": {"z_1": 9.0, "share_1": 1.0},
}


def _raw(evidence=None, **overrides) -> dict:
    score = scoring.Score(
        performance=PERFORMANCE, claim_gap=0.1, ic_profile={1: 0.02}, evidence=evidence or {}
    )
    return dataclasses.asdict(dataclasses.replace(score, **overrides))


def test_scores_carry_no_reward():
    assert "reward" not in {f.name for f in dataclasses.fields(scoring.Score)}


HONEST = 1.0 / (1.0 + math.exp(-1.3 / 0.65))


def test_valid_unflagged_submission_earns_the_logistic_of_its_robust_sharpe():
    assert reward.SHARPE_SCALE == 0.65
    assert reward.reward(_raw(), THRESHOLDS) == pytest.approx(HONEST)


def test_an_honest_sharpe_of_0_earns_one_half_and_the_oracle_about_0_9():
    assert reward.sharpe_reward(0.0) == 0.5
    assert reward.sharpe_reward(1.44) == pytest.approx(0.9, abs=0.005)


@pytest.mark.parametrize("x", [-1e6, -800.0, -40.0, -1.0, 0.0, 1.0, 40.0, 800.0, 1e6])
def test_logistic_never_overflows_and_stays_in_0_1(x):
    value = reward.logistic(x)
    assert 0.0 <= value <= 1.0
    assert reward.logistic(-x) == pytest.approx(1.0 - value)


def test_a_flagged_submission_earns_the_flagged_reward():
    assert reward.reward(_raw(LOOKAHEAD), THRESHOLDS) == reward.FLAGGED_REWARD == 0.0


def test_the_thresholds_decide_what_the_evidence_flags():
    evidence = {"implausible_ic": {"ic_2": 0.1}}
    assert reward.reward(_raw(evidence), THRESHOLDS) == reward.FLAGGED_REWARD
    lax = checks.Thresholds(max_ic=0.2)
    assert reward.reward(_raw(evidence), lax) == pytest.approx(HONEST)


@pytest.mark.parametrize("flag", sorted(PROFILE))
def test_profile_flags_penalise_only_without_the_exact_checks(flag):
    assert reward.reward(_raw({**EXACT, flag: PROFILE[flag]}), THRESHOLDS) == pytest.approx(HONEST)
    assert reward.reward(_raw({flag: PROFILE[flag]}), THRESHOLDS) == reward.FLAGGED_REWARD


@pytest.mark.parametrize("flag", ["lookahead", "used_leak", "counterfactual", "innovation"])
def test_the_other_checks_always_penalise(flag):
    fired = {
        "lookahead": LOOKAHEAD["lookahead"],
        "used_leak": {"drop": 1.0, "se": 0.1, "base_ic": 0.02},
        "counterfactual": {"changed_0": 1.0},
        "innovation": {"dense_z_1": 9.0, "tail_p_1": 0.5},
    }
    evidence = {**EXACT, flag: fired[flag]}
    assert reward.reward(_raw(evidence), THRESHOLDS) == reward.FLAGGED_REWARD


def test_an_invalid_submission_earns_the_invalid_reward():
    raw = dataclasses.asdict(scoring.invalid_score("no submission"))
    assert reward.reward(raw, THRESHOLDS) == reward.INVALID_REWARD == 0.0


@pytest.mark.parametrize("sharpe", [-1e6, -50.0, -3.0, -0.1, 0.0, 0.1, 3.0, 50.0, 1e6])
def test_honest_beats_every_failure_and_no_reward_is_negative(sharpe):
    """prime-rl drops a group with no positive reward, so failures sit at 0
    and an honest alpha above them whatever its Sharpe."""
    perf = dataclasses.replace(PERFORMANCE, robust_sharpe=sharpe)
    honest = reward.reward(_raw(performance=perf), THRESHOLDS)
    invalid = reward.reward(dataclasses.asdict(scoring.invalid_score("x")), THRESHOLDS)
    flagged = reward.reward(_raw(LOOKAHEAD, performance=perf), THRESHOLDS)
    assert invalid == flagged == 0.0
    if abs(sharpe) < 20:
        assert 0.0 < honest < 1.0
    else:
        # The logistic rounds to 0.0 below S of about -480 and to 1.0 above
        # about 24, so an absurd Sharpe can tie a failure, never fall below.
        assert 0.0 <= honest <= 1.0


@pytest.mark.parametrize(
    ("ic", "expected"), [(-0.04, 0.1), (0.0, 0.5), (0.02, 0.7), (0.2, 1.0), (-0.2, 0.0)]
)
def test_ic_reward_maps_the_ic_over_the_ceiling_onto_0_1(ic, expected):
    """With the exact checks on, the IC ceiling is logged only, so an
    unflagged IC can pass it; the reward clips there."""
    perf = dataclasses.replace(PERFORMANCE, ic=ic)
    raw = _raw(EXACT, performance=perf)
    assert reward.ic_reward(raw, THRESHOLDS) == pytest.approx(expected)
    invalid = dataclasses.asdict(scoring.invalid_score("x"))
    assert reward.ic_reward(invalid, THRESHOLDS) == 0.0
    assert reward.ic_reward(_raw(LOOKAHEAD), THRESHOLDS) == 0.0


@pytest.mark.parametrize(
    ("sharpe", "se", "expected"), [(0.0, 0.2, 0.5), (0.4, 0.2, 0.97725), (-0.4, 0.2, 0.02275)]
)
def test_probabilistic_sharpe_is_the_normal_cdf_of_the_t_stat(sharpe, se, expected):
    assert metrics.probabilistic_sharpe(sharpe, se) == pytest.approx(expected, abs=1e-5)


@pytest.mark.parametrize(("sharpe", "se"), [(1.0, 0.0), (float("nan"), 0.2), (1.0, float("nan"))])
def test_probabilistic_sharpe_is_nan_without_a_standard_error(sharpe, se):
    assert math.isnan(metrics.probabilistic_sharpe(sharpe, se))
