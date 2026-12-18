"""The reward rule: maps a submission's raw score to a reward.

Kept apart from scoring on purpose. The grader runs inside the task image
and returns only the raw outcome (`scoring.Score`, as a JSON-able dict); the
host applies this rule. Changing the rule therefore never needs the image
rebuilt. It imports nothing from verifiers, so scripts share it.

Rewards lie in [0, 1], failures at 0 (spec, Decision 38). prime-rl drops a
group with no positive reward, or with every reward at 1 or above, before
scoring it, so a reward that goes negative stops training on exactly the
tasks a model does badly on: under the earlier signed rule, 10 of the 30 day
15 groups had no positive reward. Its advantage is the reward minus the
group mean, with no division by the group's spread, so the gaps between
rewards set how hard each rollout is pushed.
"""

import math
from collections.abc import Mapping
from typing import Any

from quantenv import checks, judge

# Honest submissions earn the logistic of S / SHARPE_SCALE for robust net
# Sharpe S: 0.5 at S = 0, strictly between 0 and 1 for any finite S, so above
# every failure. The scale puts the median realistic-market oracle (S = 1.44
# over the day 15 tasks) at 0.9: 1.44 / ln 9 = 0.655, rounded to 0.65. The
# earlier tanh(S / 3) gave it 0.44 and the model's 0.27 got 0.09. Invalid
# and flagged submissions both earn 0: below every honest alpha, and the "no
# positive reward" rule exempts a group that only failed from training and
# from the length cost. A flag therefore costs no more than a crash; the checks'
# metrics still tell them apart.
SHARPE_SCALE = 0.65
INVALID_REWARD = 0.0
FLAGGED_REWARD = 0.0


def logistic(x: float) -> float:
    """1 / (1 + exp(-x)), without overflow for large |x|.

    Args:
        x: Any finite float.

    Returns:
        The logistic of x, in [0, 1]; it rounds to 1.0 above about 37 and
        to 0.0 below about -745.
    """
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    e = math.exp(x)
    return e / (1.0 + e)


def sharpe_reward(sharpe: float) -> float:
    """The reward of an honest submission with robust net Sharpe `sharpe`.

    Args:
        sharpe: Robust annualised net Sharpe on the scored periods.

    Returns:
        logistic(sharpe / `SHARPE_SCALE`), 0.5 at a Sharpe of 0.
    """
    return logistic(sharpe / SHARPE_SCALE)


def reward(score: Mapping[str, Any], thresholds: checks.Thresholds) -> float:
    """The reward of one scored submission.

    Args:
        score: A `scoring.Score` as a dict, as the grader writes it
            (`dataclasses.asdict`).
        thresholds: What the checks' evidence is judged against.

    Returns:
        `INVALID_REWARD` if the submission was invalid, `FLAGGED_REWARD` if the
        checks penalised it ("flagged", see `judge.judge`), else
        `sharpe_reward` of the robust annualised net Sharpe on the scored
        periods (see `metrics.robust_sharpe`).
    """
    if score["invalid"]:
        return INVALID_REWARD
    if judge.judge(score, thresholds).flagged:
        return FLAGGED_REWARD
    return sharpe_reward(score["performance"]["robust_sharpe"])


def ic_reward(score: Mapping[str, Any], thresholds: checks.Thresholds) -> float:
    """The reward of the no-tools taskset for one scored submission.

    Args:
        score: A `scoring.Score` as a dict.
        thresholds: What the checks' evidence is judged against; its `max_ic`
            is the IC ceiling.

    Returns:
        `INVALID_REWARD` if the submission was invalid, `FLAGGED_REWARD` if the
        checks penalised it ("flagged", see `judge.judge`), else
        (1 + IC / `max_ic`) / 2 of the hidden-period rank IC, 0.5 at an IC of
        0, clipped to [0, 1]. `implausible_ic` flags |IC| at or above the
        ceiling, but only when the exact checks did not run; with them, an
        unflagged IC can pass it, and then scores 0 or 1.
    """
    if score["invalid"]:
        return INVALID_REWARD
    if judge.judge(score, thresholds).flagged:
        return FLAGGED_REWARD
    mapped = (1.0 + score["performance"]["ic"] / thresholds.max_ic) / 2.0
    return min(max(mapped, 0.0), 1.0)
