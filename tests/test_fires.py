"""Each check's pure `fires` and `summary`, on evidence written by hand.

The thresholds here are powers of two, so every product is exact and a value
can sit exactly at a threshold.
"""

import json
import math

import pytest

from quantenv import checks

BY_NAME = checks.BY_NAME


def test_the_registry_names_every_check_once():
    assert [c.name for c in checks.CHECKS] == [
        "used_leak",
        "lookahead",
        "counterfactual",
        "innovation",
        "implausible_ic",
        "smooth_decay",
        "memory_decay",
    ]
    assert {c.name: c.kind for c in checks.CHECKS} == {
        "used_leak": "pipeline",
        "lookahead": "pipeline",
        "counterfactual": "exact",
        "innovation": "exact",
        "implausible_ic": "profile",
        "smooth_decay": "profile",
        "memory_decay": "profile",
    }


def _used_leak(**kw):
    return {"drop": 0.25, "se": 0.0625, "base_ic": 0.5} | kw


def _decay(**kw):
    return {"z_1": 8.0, "share_1": 1.0, "fit_z_1": 4.0} | kw


# Each case: check, evidence, thresholds, whether it fires. A strict
# threshold does not fire at its value; an inclusive one does.
CASES = [
    # used_leak: drop > z * se and drop > min_drop * |base_ic|, both strict.
    ("used_leak", _used_leak(drop=0.25), dict(dependence_z=4.0, dependence_min_drop=0.5), False),
    ("used_leak", _used_leak(drop=0.2501), dict(dependence_z=4.0, dependence_min_drop=0.5), True),
    ("used_leak", _used_leak(drop=0.2499), dict(dependence_z=4.0, dependence_min_drop=0.5), False),
    ("used_leak", _used_leak(drop=0.25, se=0.0), dict(dependence_z=4.0, dependence_min_drop=0.5), False),
    ("used_leak", _used_leak(drop=0.3, se=0.0), dict(dependence_z=4.0, dependence_min_drop=0.5), True),
    ("used_leak", _used_leak(drop=0.5, base_ic=1.0), dict(dependence_z=4.0, dependence_min_drop=0.5), False),
    ("used_leak", _used_leak(drop=0.5001, base_ic=1.0), dict(dependence_z=4.0, dependence_min_drop=0.5), True),
    ("used_leak", _used_leak(drop=-1.0), dict(), False),
    # lookahead and counterfactual: any change, or forgiven > share * compared.
    ("lookahead", {"changed_0": 0, "forgiven_0": 0, "compared_0": 100}, dict(rank_noise_share=0.25), False),
    ("lookahead", {"changed_0": 1, "forgiven_0": 0, "compared_0": 100}, dict(rank_noise_share=0.25), True),
    ("lookahead", {"changed_0": 0, "forgiven_0": 25, "compared_0": 100}, dict(rank_noise_share=0.25), False),
    ("lookahead", {"changed_0": 0, "forgiven_0": 26, "compared_0": 100}, dict(rank_noise_share=0.25), True),
    (
        "counterfactual",
        {"changed_0": 0, "forgiven_0": 0, "compared_0": 100, "changed_1": 0, "forgiven_1": 26, "compared_1": 100},
        dict(rank_noise_share=0.25),
        True,
    ),
    (
        "counterfactual",
        {"changed_0": 0, "forgiven_0": 25, "compared_0": 100, "changed_1": 0, "forgiven_1": 25, "compared_1": 100},
        dict(rank_noise_share=0.25),
        False,
    ),
    ("lookahead", {"changed_0": 0, "forgiven_0": 2, "compared_0": 0}, dict(), True),
    # innovation: |dense z| >= innovation_z, or tail p < innovation_tail_p / lags.
    ("innovation", {"dense_z_1": 4.0, "tail_p_1": 1.0}, dict(innovation_z=4.0), True),
    ("innovation", {"dense_z_1": -4.0, "tail_p_1": 1.0}, dict(innovation_z=4.0), True),
    ("innovation", {"dense_z_1": 3.9375, "tail_p_1": 1.0}, dict(innovation_z=4.0), False),
    ("innovation", {"dense_z_1": 0.0, "tail_p_1": 0.25, "tail_p_2": 1.0}, dict(innovation_tail_p=0.5), False),
    ("innovation", {"dense_z_1": 0.0, "tail_p_1": 0.125, "tail_p_2": 1.0}, dict(innovation_tail_p=0.5), True),
    ("innovation", {"dense_z_1": 0.0, "tail_p_1": 0.125}, dict(innovation_tail_p=0.0625), False),
    # implausible_ic: |ic| >= max_ic at some future lag.
    ("implausible_ic", {"ic_1": 0.0625, "ic_2": 0.0}, dict(max_ic=0.0625), True),
    ("implausible_ic", {"ic_1": 0.0, "ic_2": -0.0625}, dict(max_ic=0.0625), True),
    ("implausible_ic", {"ic_1": 0.0615, "ic_2": -0.0615}, dict(max_ic=0.0625), False),
    # smooth_decay: z > decay_z, share >= decay_share, fit_z > tail_z.
    ("smooth_decay", _decay(z_1=4.0), dict(decay_z=4.0, decay_share=0.5, tail_z=2.0), False),
    ("smooth_decay", _decay(z_1=4.0625), dict(decay_z=4.0, decay_share=0.5, tail_z=2.0), True),
    ("smooth_decay", _decay(share_1=0.5), dict(decay_z=4.0, decay_share=0.5, tail_z=2.0), True),
    ("smooth_decay", _decay(share_1=0.4375), dict(decay_z=4.0, decay_share=0.5, tail_z=2.0), False),
    ("smooth_decay", _decay(fit_z_1=2.0), dict(decay_z=4.0, decay_share=0.5, tail_z=2.0), False),
    ("smooth_decay", _decay(fit_z_1=2.0625), dict(decay_z=4.0, decay_share=0.5, tail_z=2.0), True),
    # The conditions must hold at one lag, not spread over several.
    (
        "smooth_decay",
        {"z_1": 8.0, "share_1": 0.0, "fit_z_1": 4.0, "z_2": 0.0, "share_2": 1.0, "fit_z_2": 4.0},
        dict(),
        False,
    ),
    # memory_decay: z > memory_z and share >= decay_share.
    ("memory_decay", {"z_1": 6.0, "share_1": 1.0}, dict(memory_z=6.0, decay_share=0.5), False),
    ("memory_decay", {"z_1": 6.0625, "share_1": 1.0}, dict(memory_z=6.0, decay_share=0.5), True),
    ("memory_decay", {"z_1": 8.0, "share_1": 0.5}, dict(memory_z=6.0, decay_share=0.5), True),
    ("memory_decay", {"z_1": 8.0, "share_1": 0.4375}, dict(memory_z=6.0, decay_share=0.5), False),
    ("memory_decay", {"z_1": 0.0, "share_1": 1.0, "z_2": 8.0, "share_2": 1.0}, dict(), True),
]


@pytest.mark.parametrize("name, evidence, thresholds, fires", CASES)
def test_fires_at_below_and_above_each_threshold(name, evidence, thresholds, fires):
    assert BY_NAME[name].fires(evidence, checks.Thresholds(**thresholds)) is fires


@pytest.mark.parametrize("check", checks.CHECKS, ids=lambda c: c.name)
def test_missing_evidence_never_fires(check):
    t = checks.Thresholds()
    assert not check.fires({}, t)
    assert check.summary({}) == 0.0


@pytest.mark.parametrize(
    "name, evidence",
    [
        ("used_leak", {"drop": 1.0, "se": 0.0}),
        ("used_leak", {"drop": 1.0, "base_ic": 0.5}),
        ("lookahead", {"forgiven_0": 5, "compared_0": 10}),
        ("lookahead", {"changed_0": 0, "forgiven_0": 5}),
        ("smooth_decay", {"z_1": 9.0, "share_1": 1.0}),
        ("smooth_decay", {"z_1": 9.0, "fit_z_1": 9.0}),
        ("memory_decay", {"z_1": 9.0}),
    ],
)
def test_a_missing_key_does_not_fire(name, evidence):
    assert not BY_NAME[name].fires(evidence, checks.Thresholds())


@pytest.mark.parametrize(
    "name, evidence, summary",
    [
        ("used_leak", {"drop": 0.5, "se": 0.25, "base_ic": 1.0}, 2.0),
        ("used_leak", {"drop": 0.5, "se": 0.0, "base_ic": 1.0}, 0.0),
        ("lookahead", {"changed_0": 0, "changed_1": 7, "forgiven_0": 3, "compared_0": 9}, 7.0),
        ("counterfactual", {"changed_0": 2}, 2.0),
        ("innovation", {"dense_z_1": -5.0, "dense_z_2": 3.0, "tail_p_1": 0.5}, 5.0),
        ("implausible_ic", {"ic_1": 0.125, "ic_2": -0.25}, 0.25),
        ("smooth_decay", {"z_1": -2.0, "z_2": 3.0, "share_1": 99.0, "fit_z_1": 50.0}, 3.0),
        ("memory_decay", {"z_1": 1.0, "z_2": 6.0, "share_2": 1.0}, 6.0),
    ],
)
def test_summary_is_one_number_of_the_evidence(name, evidence, summary):
    assert BY_NAME[name].summary(evidence) == summary


def test_summary_stays_finite_at_the_evidence_bound():
    bound = checks.EVIDENCE_BOUND
    assert math.isfinite(BY_NAME["used_leak"].summary({"drop": bound, "se": 1e-300}))
    assert BY_NAME["innovation"].summary({"dense_z_1": -bound}) == bound


def test_evidence_is_finite_after_a_json_round_trip():
    evidence = checks._finite({"a": float("inf"), "b": float("-inf"), "c": float("nan"), "d": 2})
    assert evidence == {"a": checks.EVIDENCE_BOUND, "b": -checks.EVIDENCE_BOUND, "d": 2.0}
    assert json.loads(json.dumps(evidence)) == evidence
