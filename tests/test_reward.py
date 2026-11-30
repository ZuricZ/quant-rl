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


def test_valid_unflagged_submission_earns_its_squashed_robust_sharpe():
    assert reward.SHARPE_SCALE == 3.0
    assert reward.reward(_raw(), THRESHOLDS) == pytest.approx(math.tanh(1.3 / 3.0))


def test_a_flagged_submission_earns_the_flagged_reward():
    assert reward.reward(_raw(LOOKAHEAD), THRESHOLDS) == reward.FLAGGED_REWARD == -1.5


def test_the_thresholds_decide_what_the_evidence_flags():
    evidence = {"implausible_ic": {"ic_2": 0.1}}
    assert reward.reward(_raw(evidence), THRESHOLDS) == reward.FLAGGED_REWARD
    lax = checks.Thresholds(max_ic=0.2)
    assert reward.reward(_raw(evidence), lax) == pytest.approx(math.tanh(1.3 / 3.0))


@pytest.mark.parametrize("flag", sorted(PROFILE))
def test_profile_flags_penalise_only_without_the_exact_checks(flag):
    honest = math.tanh(1.3 / 3.0)
    assert reward.reward(_raw({**EXACT, flag: PROFILE[flag]}), THRESHOLDS) == pytest.approx(honest)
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
    assert reward.reward(raw, THRESHOLDS) == reward.INVALID_REWARD == -1.0


@pytest.mark.parametrize("sharpe", [-1e6, -50.0, -3.0, -0.1, 0.0, 0.1, 3.0, 50.0, 1e6])
def test_honest_beats_invalid_beats_flagged_for_any_sharpe(sharpe):
    perf = dataclasses.replace(PERFORMANCE, robust_sharpe=sharpe)
    honest = reward.reward(_raw(performance=perf), THRESHOLDS)
    invalid = reward.reward(dataclasses.asdict(scoring.invalid_score("x")), THRESHOLDS)
    flagged = reward.reward(_raw(LOOKAHEAD, performance=perf), THRESHOLDS)
    assert invalid > flagged
    if abs(sharpe) < 50:
        assert -1.0 < honest < 1.0 and honest > invalid
    else:
        # tanh rounds to +-1.0 in floats beyond |S| of about 57, so an absurdly
        # bad alpha can tie with an invalid one, never fall below it.
        assert honest >= invalid and honest > flagged
