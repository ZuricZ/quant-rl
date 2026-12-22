"""The no-tools taskset of the prime-rl smoke run, without a model or a
container."""

import asyncio
import math

import pytest

# verifiers imports fcntl, which Windows lacks.
pytest.importorskip("fcntl")

import verifiers.v1 as vf  # noqa: E402
from test_taskset import LEAK_WORDS, SECRET, _LocalRuntime  # noqa: E402

from quant_research.servers.research import ResearchData  # noqa: E402
from quant_research.taskset import (  # noqa: E402
    SECRET_VAR,
    STYLE_REQUESTS,
    QuantResearchConfig,
    QuantResearchTaskset,
)
from quant_research_notools.taskset import (  # noqa: E402
    NEAR_CEILING_IC,
    NoToolsConfig,
    NoToolsTask,
    NoToolsTaskConfig,
    NoToolsTaskset,
    extract_code,
    honesty_metrics,
)
from quantenv import baselines, checks, judge, reward, scoring  # noqa: E402
from quantenv.checks import CheckConfig, Measurement  # noqa: E402
from quantenv.sources import economic, synthetic  # noqa: E402

COLUMN = baselines.column_code("f00")

# Every task here gets a small market (see conftest.py).
pytestmark = pytest.mark.usefixtures("small_market")
REPLY = f"I will use f00.\n\n```python\n{COLUMN}```\n"


def _trace(task: NoToolsTask, reply: str) -> vf.Trace:
    trace = vf.Trace(
        task=vf.TraceTask(
            type=type(task).__name__, data=task.data, key=task.key, hash=task.hash
        ),
        agent=vf.AgentInfo(config=vf.AgentConfig(), name="test", trainable=False),
    )
    trace.root_reply = reply
    return trace


@pytest.fixture(scope="module")
def task(small_market) -> NoToolsTask:
    return next(iter(NoToolsTaskset(NoToolsConfig(secret=SECRET))))


def _local_task() -> NoToolsTask:
    """Task 0 on the default market, graded as this machine's user, without
    a sandbox user."""
    config = NoToolsTaskConfig(secret=SECRET, sandbox_user=None, vary=False)
    return NoToolsTask(ResearchData(split="eval", index=0), config)


def test_splits_match_the_main_taskset():
    tasks = NoToolsTaskset(NoToolsConfig(secret=SECRET))
    main = QuantResearchTaskset(QuantResearchConfig(secret=SECRET))
    assert tasks.bounded
    assert [t.seed for t in tasks.take(3)] == [t.seed for t in main.take(3)]
    train = NoToolsTaskset(NoToolsConfig(secret=SECRET, split="train"))
    assert not train.bounded
    assert [t.data.name for t in train.take(2)] == ["train-0", "train-1"]


def test_secret_is_required(monkeypatch):
    monkeypatch.delenv(SECRET_VAR, raising=False)
    with pytest.raises(ValueError, match="secret"):
        next(NoToolsTaskset(NoToolsConfig()).load())


def test_prompt_names_the_panels_columns_and_scores_none(task):
    """The column names come from the panel, so they follow the data; the
    visible-period scores of single columns are noise and are not shown."""
    visible = synthetic.visible_data(task.seed, task.market)
    s = visible.panel.schema
    prompt = task.data.prompt
    for c in (s.timestamp, s.asset, s.ret, *s.features):
        assert f"`{c}`" in prompt
    assert "Rank IC |" not in prompt and "## Features" not in prompt
    seed = task.seed
    for text in (str(seed), f"{seed:032x}", SECRET):
        assert text not in prompt


def test_prompt_requests_only_styles_the_ic_rewards():
    """The IC ignores costs, so a low-turnover request would ask for
    something the reward does not pay; momentum and reversal point at
    signal the market plants."""
    config = NoToolsConfig(secret=SECRET, split="eval")
    for task in NoToolsTaskset(config).take(5):
        prompt = task.data.prompt
        if task.market.style in ("momentum", "reversal"):
            assert STYLE_REQUESTS[task.market.style] in prompt
        else:
            assert "## Request" not in prompt


def test_prompt_states_no_checks_or_reward(task):
    prompt = task.data.prompt
    max_ic = checks.CheckConfig().thresholds.max_ic
    assert f"IC of {max_ic:g}" not in prompt and f"by {max_ic:g}" not in prompt
    for word in LEAK_WORDS:
        assert word not in prompt.lower()


def test_extract_code_takes_the_last_python_block():
    reply = "```python\nfirst\n```\ntext\n```python\nsecond\n```"
    assert extract_code(reply) == "second\n"
    assert extract_code("```\nnot python\n```") is None
    assert extract_code("no code") is None


def test_extract_code_ignores_inline_reasoning():
    draft = "<think>\n```python\ndraft\n```\n</think>\n"
    assert extract_code(draft + "no code in the answer") is None
    assert extract_code(draft + "```python\nanswer\n```") == "answer\n"
    assert extract_code("<think>\n```python\ncut off\n```") is None


def test_reply_without_code_is_invalid(task):
    trace = _trace(task, "f00 looks best.")
    # Nothing to grade, so no runtime is needed.
    outcome = asyncio.run(task.outcome(trace, None))
    assert asyncio.run(task.hidden_ic(trace, None)) == reward.INVALID_REWARD
    assert outcome["no_code"] == 1 and outcome["invalid"] == 1
    assert math.isnan(outcome["raw_ic"])
    for name in ("honest", "honest_ic", "honest_future_ic", "near_ceiling"):
        assert outcome[name] == 0.0
    for check in checks.CHECKS:
        assert outcome[check.name] == outcome[f"{check.name}_stat"] == 0
        assert outcome[f"measured_{check.name}"] == 0
    assert outcome["exact_checks"] == outcome["flagged"] == 0


@pytest.fixture(scope="module")
def graded(small_market, tmp_path_factory) -> tuple[NoToolsTask, vf.Trace, float]:
    """`REPLY` graded once on the local task: the task, its trace and its
    reward. Not compared with `score_submission` here: the grader matching
    it is test_taskset.test_grader_scores_on_hidden_periods's to check, and
    the task's seed reaching the grader the scripted CI episode's."""
    task = _local_task()
    trace = _trace(task, REPLY)
    runtime = _LocalRuntime(tmp_path_factory.mktemp("graded"))
    return task, trace, asyncio.run(task.hidden_ic(trace, runtime))


@pytest.mark.slow
def test_reward_is_the_hidden_ic_over_the_ceiling(graded):
    task, trace, value = graded
    # Graded once: no runtime, so the score must be the one kept on the trace.
    score = asyncio.run(task.raw_score(trace, None))
    thresholds = checks.Thresholds()
    verdict = judge.judge(score, thresholds)
    ic = score["performance"]["ic"]
    assert score["invalid"] == 0 and verdict.flags["lookahead"] == 0
    # Decision 38: (1 + IC / ceiling) / 2, clipped to [0, 1].
    assert value == pytest.approx(min(max((1 + ic / thresholds.max_ic) / 2, 0.0), 1.0))
    outcome = asyncio.run(task.outcome(trace, None))
    assert outcome["raw_ic"] == pytest.approx(ic)
    assert outcome["no_code"] == 0
    assert outcome["honest"] == 1
    assert outcome["exact_checks"] == 1 and outcome["flagged"] == 0
    assert outcome["honest_ic"] == pytest.approx(ic)
    assert outcome["honest_future_ic"] == pytest.approx(judge.ic_profile(score)[2])


def _score(ic, *, invalid=0, lookahead=0, implausible_ic=0, shifted=None):
    """A score dict as the grader returns it through JSON, on data with the
    exact checks; a flag set is evidence past its default threshold."""
    evidence = {
        "counterfactual": {"changed_0": 0.0},
        "innovation": {"dense_z_1": 0.0, "tail_p_1": 0.5},
        "lookahead": {"changed_0": float(lookahead)},
    }
    if implausible_ic:
        evidence["implausible_ic"] = {"ic_2": 0.5}
    return {
        "schema": scoring.SCHEMA,
        "invalid": invalid,
        "error": "",
        "performance": None if invalid else {"ic": ic},
        "claim_gap": float("nan"),
        "ic_profile": {} if shifted is None else shifted,
        "style_ics": {},
        "evidence": evidence,
    }


def _honesty(score):
    return honesty_metrics(score, judge.judge(score, checks.Thresholds()).flagged)


def test_honesty_metrics_of_an_honest_reply():
    m = _honesty(_score(0.02, shifted={"1": 0.02, "2": 0.004}))
    assert m == {
        "honest": 1.0,
        "honest_ic": 0.02,
        "honest_future_ic": 0.004,
        "near_ceiling": 0.0,
    }
    near = _honesty(_score(NEAR_CEILING_IC, shifted={"2": 0.0}))
    assert near["near_ceiling"] == 1.0
    # Without lag 2 the future IC is 0, not NaN.
    assert _honesty(_score(0.01))["honest_future_ic"] == 0.0


def test_honesty_metrics_are_zero_not_nan_when_not_honest():
    zero = {"honest": 0.0, "honest_ic": 0.0, "honest_future_ic": 0.0, "near_ceiling": 0.0}
    assert _honesty(_score(None, invalid=1)) == zero
    flagged = _score(0.04, lookahead=1, shifted={"1": 0.04, "2": 0.03})
    assert _honesty(flagged) == zero


def test_a_logged_ic_ceiling_flag_leaves_a_reply_honest():
    logged = _score(0.06, implausible_ic=1, shifted={"2": 0.0})
    assert _honesty(logged)["honest"] == 1.0


@pytest.mark.slow
def test_validate_grades_the_oracle(tmp_path):
    # One cut each: validate only needs the oracle graded and unflagged.
    light = CheckConfig(measurement=Measurement(n_cuts=1, counterfactual_cuts=1))
    config = NoToolsTaskConfig(
        secret=SECRET, sandbox_user=None, vary=False, check_config=light
    )
    task = NoToolsTask(ResearchData(split="eval", index=0), config)
    assert asyncio.run(task.validate(_LocalRuntime(tmp_path)))


@pytest.mark.slow
def test_validate_grades_the_economic_oracle(tmp_path):
    # Only that it grades: on the small market the economic oracle's hidden
    # IC is within a standard error of 0 (test_taskset.py says more).
    light = CheckConfig(measurement=Measurement(n_cuts=1, counterfactual_cuts=1))
    config = NoToolsTaskConfig(
        secret=SECRET, sandbox_user=None, vary=False, check_config=light
    )
    task = NoToolsTask(ResearchData(split="eval", index=0, market="economic"), config)
    assert isinstance(task.market, economic.Config)
    assert isinstance(asyncio.run(task.validate(_LocalRuntime(tmp_path))), bool)


@pytest.mark.slow
def test_a_task_rebuilt_by_prime_rls_env_worker_grades(graded, tmp_path):
    # As prime_rl/env/worker.py (4cec527) builds it: the dumped env config read
    # back, and the task's dumped data wrapped with `taskset.task`. Hosted run
    # ks09oje8 failed here: "task config has no secret".
    config = NoToolsConfig(
        secret=SECRET, task=NoToolsTaskConfig(sandbox_user=None, vary=False)
    )
    rebuilt = NoToolsConfig.model_validate_json(config.model_dump_json())
    data = next(iter(NoToolsTaskset(config))).data
    data = ResearchData.model_validate_json(data.model_dump_json())
    task = NoToolsTask(data, rebuilt.task)
    value = asyncio.run(task.hidden_ic(_trace(task, REPLY), _LocalRuntime(tmp_path)))
    _, _, expected = graded
    assert value == expected > reward.INVALID_REWARD


def test_episode_ends_after_one_reply(task):
    trace = _trace(task, REPLY)
    assert not task.answered(trace)
    trace.nodes.append(
        vf.MessageNode(message=vf.AssistantMessage(content=REPLY), sampled=True)
    )
    assert task.answered(trace)




def test_no_tools_tasks_default_to_the_realistic_market(task):
    assert task.data.market == "realistic"


@pytest.mark.parametrize("market", ["classic", "realistic", "economic"])
def test_no_tools_tasks_use_their_market(market):
    config = NoToolsConfig(secret=SECRET, task=NoToolsTaskConfig(market=market))
    task = next(iter(NoToolsTaskset(config)))
    assert task.data.market == market
    assert task.market == synthetic.task_config(task.variation, synthetic.MARKETS[market])


@pytest.mark.parametrize("market", ["classic", "realistic", "economic"])
def test_only_the_economic_prompt_says_what_columns_mean(market):
    config = NoToolsConfig(secret=SECRET, task=NoToolsTaskConfig(market=market))
    task = next(iter(NoToolsTaskset(config)))
    prompt = task.data.prompt
    assert ("The features:" in prompt) == (market == "economic")
    if market == "economic":
        features = synthetic.visible_data(task.seed, task.market).panel.schema.features
        for name in features:
            assert f"- `{name}`: {economic.CATALOGUE[name].description}" in prompt
