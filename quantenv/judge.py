"""The host's judgement of a score: every threshold and the penalty policy.

The grader measures (`scoring.Score` holds each check's evidence); this
module decides, so changing a threshold or the policy never needs the task
image rebuilt and applies exactly to any past score that carries evidence.
It imports nothing from verifiers, so scripts share it.
"""

import dataclasses
from collections.abc import Mapping
from typing import Any

from quantenv import checks

# The one flag of an old score that stands for two checks. Scores from before
# the decay split had no such flag (they folded the decay outcome into
# `implausible_ic`), so for those both decay flags read as 0: an
# informational loss only, since the penalty reads `implausible_ic`.
_OLD_DECAY = "decay"
# The flags that were the penalty before the exact checks.
_OLD_PENALTY = ("used_leak", "lookahead", "implausible_ic")


@dataclasses.dataclass(frozen=True)
class Verdict:
    """What the host makes of a score.

    Attributes:
        flags: For every check in `checks.CHECKS`, 1 if it fired, else 0
            (also when it was not measured).
        measured: For every check, 1 if the score has its evidence.
        exact: 1 if every exact check was measured, else 0.
        flagged: 1 if the submission is penalised for lookahead, else 0.
            The one flag the reward reads.
    """

    flags: dict[str, int]
    measured: dict[str, int]
    exact: int
    flagged: int


def judge(score: Mapping[str, Any], thresholds: checks.Thresholds) -> Verdict:
    """Judges a score.

    Exact and pipeline checks always count towards the penalty. Profile
    checks count only when the exact checks did not all run: where they ran,
    the profile flags are reported, for calibration, but not penalised.

    A score without `schema` (from before evidence) is judged from its
    stored flags by the rule of its time, and `thresholds` do not apply: its
    `decay` sets both decay flags, a flag it lacks is 0, and a missing
    `flagged` is any of the three flags that were the penalty then. A row of
    a results table or a trace's metrics, which hold those flags, is read the
    same way.

    Args:
        score: A `scoring.Score` as a dict, also after a trip through JSON.
        thresholds: The thresholds to judge the evidence against.

    Returns:
        The verdict.
    """
    if "schema" not in score:
        return _judge_stored(score)
    evidence = score["evidence"]
    measured = {c.name: int(c.name in evidence) for c in checks.CHECKS}
    flags = {
        c.name: int(measured[c.name] and c.fires(evidence[c.name], thresholds))
        for c in checks.CHECKS
    }
    exact = int(all(measured[c.name] for c in checks.CHECKS if c.kind == "exact"))
    counted = any(
        flags[c.name] for c in checks.CHECKS if c.kind != "profile" or not exact
    )
    return Verdict(flags, measured, exact, int(counted))


def check_metrics(score: Mapping[str, Any], verdict: Verdict) -> dict[str, float]:
    """The checks' part of a taskset's metrics.

    Always finite, as Hosted Training drops a metric that is NaN for any
    rollout: a check without evidence reports 0 for its statistic.

    Args:
        score: The judged score as a dict.
        verdict: `judge(score, ...)`.

    Returns:
        For each check in `checks.CHECKS`: `<name>`, its flag; `<name>_stat`,
        its `summary`; `measured_<name>`, whether it ran. Then `exact_checks`
        and `flagged` of the verdict.
    """
    evidence = score.get("evidence", {})
    out: dict[str, float] = {}
    for check in checks.CHECKS:
        out[check.name] = float(verdict.flags[check.name])
        out[f"{check.name}_stat"] = (
            check.summary(evidence[check.name]) if check.name in evidence else 0.0
        )
        out[f"measured_{check.name}"] = float(verdict.measured[check.name])
    return out | {"exact_checks": float(verdict.exact), "flagged": float(verdict.flagged)}


def ic_profile(score: Mapping[str, Any]) -> dict[int, float]:
    """A score's IC profile, whatever its version.

    Args:
        score: A score as a dict, also after a trip through JSON (lags as
            text); a score without `schema` calls the profile `shifted_ics`.

    Returns:
        The mean rank IC by lag (`checks.shifted_ics`); empty if the score
        has none.
    """
    stored = score["ic_profile"] if "schema" in score else score.get("shifted_ics")
    return {int(lag): ic for lag, ic in (stored or {}).items()}


def _judge_stored(score: Mapping[str, Any]) -> Verdict:
    """The verdict an old score stored."""
    stored = {
        c.name: score.get(_OLD_DECAY if c.name.endswith("_decay") else c.name)
        for c in checks.CHECKS
    }
    flags = {name: int(bool(value)) for name, value in stored.items()}
    measured = {name: int(value is not None) for name, value in stored.items()}
    if score.get("flagged") is not None:
        flagged = int(bool(score["flagged"]))
    else:
        flagged = int(any(score.get(name) for name in _OLD_PENALTY))
    return Verdict(flags, measured, int(bool(score.get("exact_checks"))), flagged)
