"""The host's judgement of a score, from evidence and from old stored flags."""

import dataclasses
import gzip
import json
import math
from pathlib import Path

import pytest

from quantenv import checks, judge, metrics, scoring

THRESHOLDS = checks.Thresholds()
DAY12 = Path(__file__).resolve().parent.parent / "results" / "day12" / "traces"
PERFORMANCE = metrics.Performance(1000, 0.02, *[0.0] * 6, 3, *[0.0] * 4)
EVIDENCE = {
    "used_leak": {"drop": 0.001, "se": 0.01, "base_ic": 0.02},
    "lookahead": {"changed_0": 0.0, "forgiven_0": 2.0, "compared_0": 1000.0},
    "counterfactual": {"changed_0": 4.0, "forgiven_0": 0.0, "compared_0": 1000.0},
    "innovation": {"dense_z_1": 0.5, "tail_p_1": 0.4, "exceedances_1": 3.0, "periods_1": 100.0},
    "implausible_ic": {"ic_1": 0.01, "ic_2": 0.0},
    "smooth_decay": {"z_3": 1.0, "share_3": 0.1, "fit_z_3": 5.0},
}


def _score(evidence=None) -> scoring.Score:
    return scoring.Score(
        performance=PERFORMANCE,
        claim_gap=0.1,
        ic_profile={-1: 0.3, 1: 0.02, 2: 0.0},
        style_ics={"reversal": 0.1},
        evidence=EVIDENCE if evidence is None else evidence,
    )


def test_a_score_survives_json_and_judges_the_same():
    score = _score()
    raw = dataclasses.asdict(score)
    loaded = json.loads(json.dumps(raw))
    assert loaded["schema"] == scoring.SCHEMA
    assert set(loaded["ic_profile"]) == {"-1", "1", "2"}
    assert judge.judge(loaded, THRESHOLDS) == judge.judge(raw, THRESHOLDS)
    for evidence in loaded["evidence"].values():
        assert all(math.isfinite(v) for v in evidence.values())


def test_judging_flags_what_fires_and_counts_the_penalty():
    verdict = judge.judge(dataclasses.asdict(_score()), THRESHOLDS)
    assert [name for name, fired in verdict.flags.items() if fired] == ["counterfactual"]
    assert verdict.measured["memory_decay"] == 0 and verdict.measured["used_leak"] == 1
    # The innovation and counterfactual checks both measured.
    assert verdict.exact == 1 and verdict.flagged == 1
    assert set(verdict.flags) == {c.name for c in checks.CHECKS}


def test_a_profile_flag_counts_only_without_the_exact_checks():
    fired = {"implausible_ic": {"ic_2": 0.9}}
    without = judge.judge(dataclasses.asdict(_score(fired)), THRESHOLDS)
    assert without.exact == 0 and without.flagged == 1
    with_exact = {**fired, **{k: EVIDENCE[k] for k in ("innovation",)}}
    with_exact["counterfactual"] = {"changed_0": 0.0}
    judged = judge.judge(dataclasses.asdict(_score(with_exact)), THRESHOLDS)
    assert judged.flags["implausible_ic"] == 1 and judged.exact == 1
    assert judged.flagged == 0


def test_the_thresholds_move_the_verdict_of_the_same_score():
    raw = dataclasses.asdict(_score({"implausible_ic": {"ic_2": 0.06}}))
    assert judge.judge(raw, THRESHOLDS).flagged == 1
    assert judge.judge(raw, checks.Thresholds(max_ic=0.1)).flagged == 0


def test_an_invalid_score_has_no_evidence_and_no_flag():
    verdict = judge.judge(dataclasses.asdict(scoring.invalid_score("x")), THRESHOLDS)
    assert verdict.flagged == 0 and verdict.exact == 0
    assert not any(verdict.flags.values()) and not any(verdict.measured.values())


def test_a_pr_36_score_is_judged_from_its_stored_flags():
    stored = {
        "performance": None, "claim_gap": 0.0, "used_leak": 0, "lookahead": 0,
        "implausible_ic": 1, "invalid": 0, "shifted_ics": {}, "style_ics": {},
        "error": "", "innovation": 0, "counterfactual": 0, "decay": 1,
        "exact_checks": 1, "flagged": 0,
    }
    verdict = judge.judge(stored, THRESHOLDS)
    assert verdict.flags["smooth_decay"] == verdict.flags["memory_decay"] == 1
    assert verdict.flags["implausible_ic"] == 1 and verdict.flags["lookahead"] == 0
    assert verdict.exact == 1 and verdict.flagged == 0
    assert judge.judge({**stored, "flagged": 1}, THRESHOLDS).flagged == 1
    # Thresholds do not apply to what was stored.
    assert judge.judge(stored, checks.Thresholds(max_ic=9.0)) == verdict


def test_a_score_from_before_the_exact_checks_is_penalised_by_the_old_rule():
    old = {"used_leak": 0, "lookahead": 0, "implausible_ic": 0, "invalid": 0}
    verdict = judge.judge(old, THRESHOLDS)
    assert verdict.flagged == 0 and verdict.exact == 0
    assert not any(verdict.flags.values())
    for flag in ("used_leak", "lookahead", "implausible_ic"):
        assert judge.judge({**old, flag: 1}, THRESHOLDS).flagged == 1
    # The new flags were not penalties then.
    assert judge.judge({**old, "decay": 1, "innovation": 1}, THRESHOLDS).flagged == 0


def _day12_scores() -> list[dict]:
    scores = []
    for path in sorted(DAY12.glob("*.jsonl.gz")):
        with gzip.open(path, "rt") as lines:
            for line in lines:
                for trace in json.loads(line)["traces"]:
                    score = (trace.get("info") or {}).get("score")
                    if score is not None:
                        scores.append(score)
    return scores


def test_day12_scores_are_judged_by_the_rule_of_their_time():
    scores = _day12_scores()
    assert scores and all("schema" not in s for s in scores)
    assert any(not s["invalid"] for s in scores)
    for score in scores:
        verdict = judge.judge(score, THRESHOLDS)
        old_rule = int(any(score[f] for f in ("used_leak", "lookahead", "implausible_ic")))
        assert verdict.flagged == old_rule
        assert verdict.exact == 0
        assert verdict.flags["lookahead"] == score["lookahead"]


@pytest.mark.parametrize("name", [c.name for c in checks.CHECKS])
def test_every_check_is_judged_missing_as_not_fired(name):
    verdict = judge.judge(dataclasses.asdict(_score({})), THRESHOLDS)
    assert verdict.flags[name] == 0 and verdict.measured[name] == 0


def test_check_metrics_hold_a_flag_a_statistic_and_whether_it_ran():
    raw = json.loads(json.dumps(dataclasses.asdict(_score())))
    out = judge.check_metrics(raw, judge.judge(raw, THRESHOLDS))
    for check in checks.CHECKS:
        assert {check.name, f"{check.name}_stat", f"measured_{check.name}"} <= out.keys()
    assert out["counterfactual"] == 1.0 and out["counterfactual_stat"] == 4.0
    assert out["innovation_stat"] == 0.5 and out["innovation"] == 0.0
    # A check that did not run reports 0, not NaN.
    assert out["memory_decay_stat"] == 0.0 and out["measured_memory_decay"] == 0.0
    assert out["exact_checks"] == 1.0 and out["flagged"] == 1.0
    assert all(math.isfinite(v) for v in out.values())


def test_the_ic_profile_reads_every_version_with_integer_lags():
    raw = json.loads(json.dumps(dataclasses.asdict(_score())))
    assert judge.ic_profile(raw) == {-1: 0.3, 1: 0.02, 2: 0.0}
    assert judge.ic_profile({"shifted_ics": {"1": 0.1}}) == {1: 0.1}
    assert judge.ic_profile({}) == {}
