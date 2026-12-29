"""The quant research taskset and toolset, without a model or a container."""

import asyncio
import dataclasses
import functools
import json
import math
import os
import re
import subprocess
import sys
import tomllib
import typing
from pathlib import Path

import pytest
from pydantic import SecretStr, ValidationError

# verifiers imports fcntl, which Windows lacks.
pytest.importorskip("fcntl")

import verifiers.v1 as vf  # noqa: E402
from conftest import SMALL_MARKET  # noqa: E402

from quant_research import grade, taskset  # noqa: E402
from quant_research.servers.research import (  # noqa: E402
    DOC_LIMIT,
    MarketName,
    ResearchConfig,
    backtest_report,
    backtest_scope,
    ResearchData,
    ResearchState,
    ResearchToolset,
)
from quant_research.taskset import (  # noqa: E402
    QuantResearchConfig,
    QuantResearchTask,
    QuantResearchTaskConfig,
    QuantResearchTaskset,
)
from quantenv import baselines, checks, judge, metrics, reward, scoring, walkforward  # noqa: E402
from quant_research_notools.taskset import (  # noqa: E402
    NoToolsConfig,
    NoToolsTaskset,
)
from quantenv.sources import briefs, economic, synthetic  # noqa: E402

COLUMN = baselines.column_code("f00")
SECRET = "a-test-secret-value"

# Every task here gets a small market (see conftest.py).
pytestmark = pytest.mark.usefixtures("small_market")
DATA = ResearchData(split="eval", index=0)


# Agent code runs as this process's user: switching to the sandbox user needs
# root, and tests/test_sandbox.py covers that path.
TOOLS = ResearchConfig(sandbox_user=None)


def _config(**task) -> QuantResearchConfig:
    task.setdefault("tools", TOOLS)
    return QuantResearchConfig(secret=SECRET, task=QuantResearchTaskConfig(**task))


def _toolset(budget: int = 2) -> ResearchToolset:
    tools = ResearchToolset(ResearchConfig(budget=budget, sandbox_user=None))
    asyncio.run(tools.setup_task(DATA))
    # Outside a call the toolset sees its inert state; the host's Task.setup
    # puts the seed there in a rollout.
    tools.state.seed = f"{synthetic.dataset_seed(0, SECRET, 'eval'):032x}"
    return tools


def _trace(task: QuantResearchTask, state: ResearchState) -> vf.Trace:
    return vf.Trace(
        task=vf.TraceTask(
            type=type(task).__name__, data=task.data, key=task.key, hash=task.hash
        ),
        state=state,
        agent=vf.AgentInfo(config=vf.AgentConfig(), name="test", trainable=False),
    )


@pytest.fixture(scope="module")
def task(small_market) -> QuantResearchTask:
    return next(iter(QuantResearchTaskset(_config())))


def test_train_and_eval_seeds_are_disjoint():
    seeds = {
        split: {synthetic.dataset_seed(i, SECRET, split) for i in range(10_000)}
        for split in ("train", "eval")
    }
    assert len(seeds["train"]) == len(seeds["eval"]) == 10_000
    assert not seeds["train"] & seeds["eval"]


@pytest.mark.slow
def test_eval_split_is_30_named_tasks_and_train_is_infinite():
    eval_set = QuantResearchTaskset(_config())
    assert eval_set.bounded
    tasks = list(eval_set)
    assert len(tasks) == 30
    assert tasks[0].data.name == "eval-0" and tasks[-1].data.name == "eval-29"
    train = QuantResearchTaskset(QuantResearchConfig(secret=SECRET, split="train"))
    assert not train.bounded
    assert [t.data.name for t in train.take(2)] == ["train-0", "train-1"]


def test_secret_is_required_and_hidden_from_repr(monkeypatch):
    monkeypatch.delenv(taskset.SECRET_VAR, raising=False)
    # verifiers' CLI builds the config with defaults before reading flags, so
    # the field may be unset; the taskset draws no task without it.
    config = QuantResearchConfig()
    with pytest.raises(ValueError, match="secret"):
        next(QuantResearchTaskset(config).load())
    config = _config()
    assert SECRET not in repr(config) and SECRET not in str(config)
    # A masked config read back must fail loudly, not run on the mask.
    with pytest.raises(ValidationError):
        QuantResearchConfig(secret="**********")


def _worker_task(taskset_cls, config):
    """A task as prime-rl's env worker builds it (prime_rl/env/worker.py at
    4cec527): the env config dumped and validated again, then the task's
    dumped data wrapped in the declared Task with `taskset.task`."""
    rebuilt = type(config).model_validate(config.model_dump(mode="json"))
    task = next(iter(taskset_cls(config)))
    data = type(task.data).model_validate(task.data.model_dump(mode="json"))
    return type(task)(data, rebuilt.task), task


@pytest.mark.parametrize(
    "taskset_cls, config",
    [
        (QuantResearchTaskset, QuantResearchConfig(secret=SECRET, split="train")),
        (NoToolsTaskset, NoToolsConfig(secret=SECRET, split="train")),
    ],
)
def test_a_task_rebuilt_by_prime_rls_env_worker_keeps_the_secret(taskset_cls, config):
    rebuilt, task = _worker_task(taskset_cls, config)
    assert rebuilt.seed == task.seed == synthetic.dataset_seed(0, SECRET, "train")


def test_a_task_secret_that_disagrees_with_the_taskset_is_refused(monkeypatch):
    monkeypatch.delenv(taskset.SECRET_VAR, raising=False)
    other = QuantResearchTaskConfig(secret="other")
    with pytest.raises(ValidationError, match="task.secret"):
        QuantResearchConfig(secret=SECRET, task=other)
    # Set on the task alone, it would be overwritten with no secret at all.
    with pytest.raises(ValidationError, match="task.secret"):
        QuantResearchConfig(task=other)


def test_a_config_copied_with_a_new_secret_is_refused():
    # model_copy skips validation, so the task's copy keeps the old secret.
    config = QuantResearchConfig(secret=SECRET)
    stale = config.model_copy(update={"secret": SecretStr("other")})
    with pytest.raises(ValueError, match="task.secret"):
        next(QuantResearchTaskset(stale).load())
    with pytest.raises(ValueError, match="task.secret"):
        notools = NoToolsConfig(secret=SECRET)
        next(NoToolsTaskset(notools.model_copy(update={"secret": SecretStr("other")})).load())


@pytest.mark.parametrize(
    "taskset_cls, config",
    [
        (QuantResearchTaskset, QuantResearchConfig(secret=SECRET, split="train")),
        (NoToolsTaskset, NoToolsConfig(secret=SECRET, split="train")),
    ],
)
def test_tasks_ask_for_room_to_grade_the_largest_markets(taskset_cls, config):
    # Prime sandboxes default to 1 CPU and 2 GB; grading a 250-asset market
    # peaks near 3 GB, and the worker was killed ("worker process died").
    resources = next(iter(taskset_cls(config))).data.resources
    assert resources.memory >= 6 and resources.cpu >= 2


def test_secret_falls_back_to_the_environment(monkeypatch):
    monkeypatch.setenv(taskset.SECRET_VAR, SECRET)
    assert QuantResearchConfig().secret.get_secret_value() == SECRET
    assert NoToolsConfig().task.secret.get_secret_value() == SECRET
    # A secret that is set wins over the environment.
    assert QuantResearchConfig(secret="other").secret.get_secret_value() == "other"
    monkeypatch.setenv(taskset.SECRET_VAR, "")
    assert QuantResearchConfig().secret is None


def test_seed_stays_out_of_published_task_data(task, tmp_path):
    seed = synthetic.dataset_seed(0, SECRET, "eval")
    trace = _trace(task, ResearchState())
    asyncio.run(task.setup(trace, _LocalRuntime(tmp_path)))
    assert trace.state.seed == f"{seed:032x}"
    published = trace.to_json().decode()
    for text in (str(seed), f"{seed:032x}", SECRET):
        assert text not in published
        assert text not in task.data.prompt


def test_prompt_shows_a_subclass_to_copy_and_the_pinned_libraries():
    """Replies that copy the interface block must still subclass `Alpha`:
    showing `class Alpha:` itself led 17 of 60 base-model replies to
    redefine it."""
    config = _config(tools=ResearchConfig(sandbox_user=None))
    prompt = next(iter(QuantResearchTaskset(config))).data.prompt
    first_block = prompt.split("```python\n", 1)[1].split("```", 1)[0]
    assert "class Alpha:" not in prompt
    assert first_block.startswith("class MyAlpha(Alpha):")
    # The prompt states the environment (libraries, tools, limits), not fixes
    # for the polars mistakes one model makes: those are for the agent to find
    # out with its tools, and for training to teach (results/day15).
    assert "Polars notes" not in prompt and "min_samples" not in prompt
    # The libraries named are the ones pinned.
    project = tomllib.loads((Path(__file__).parents[1] / "pyproject.toml").read_text())
    deps = project["project"]["dependencies"]
    pins = dict(dep.split("==") for dep in deps if "==" in dep)
    for name in ("polars", "polars-ds", "scikit-learn", "scipy", "numpy"):
        assert f"{name} {pins[name]}" in prompt
    assert "nothing else" in prompt


# Words that would describe a check or the reward; neither belongs in a prompt.
LEAK_WORDS = (
    "ceiling",
    "flag",
    "caught",
    "penal",
    "reward",
    "lookahead",
    "implausible",
    "decay",
    "fades",
    "scores -",
)


# The analyze tool's own diagnostic, named in the Method and Tools sections
# (spec, Decision 31): a property of a feature, not of a check.
ANALYZE_PHRASES = ("how fast its IC decays", "IC decay")


def test_prompt_states_no_checks_or_reward():
    prompt = next(iter(QuantResearchTaskset(_config()))).data.prompt
    for phrase in ANALYZE_PHRASES:
        assert phrase in prompt
        prompt = prompt.replace(phrase, "")
    max_ic = QuantResearchTaskConfig().check_config.thresholds.max_ic
    assert f"IC of {max_ic:g}" not in prompt
    for word in LEAK_WORDS:
        assert word not in prompt.lower()
    assert "only a submitted alpha counts" in prompt


@pytest.mark.parametrize("hidden", [False, True])
@pytest.mark.parametrize("variation", [None, synthetic.variation_seed(3, "eval", 0)])
def test_prompt_rows_match_the_data(hidden, variation):
    seed = synthetic.dataset_seed(0, "x", "eval")
    market = synthetic.task_config(variation)
    load = synthetic.hidden_data if hidden else synthetic.visible_data
    data = load(seed, market)
    assert taskset.run_rows(hidden, market) == walkforward.run_rows(
        data.panel, walkforward.WalkForward(), data.start
    )


def test_varied_prompts_state_the_requested_style():
    """Each request points at what the market plants or costs; "any" and
    "combination" ask for nothing."""
    tasks = list(QuantResearchTaskset(_config()).take(5))
    # Eval task i is drawn with the i-th style.
    assert [t.market.style for t in tasks] == list(synthetic.STYLES)
    for task in tasks:
        prompt = task.data.prompt
        request = taskset.STYLE_REQUESTS.get(task.market.style)
        if request:
            assert f"## Request\n\n{request}" in prompt
        else:
            assert "## Request" not in prompt
        assert "## Example" not in prompt
    unvaried = next(iter(QuantResearchTaskset(_config(vary=False)))).data.prompt
    assert "## Request" not in unvaried


def test_style_metrics_measure_honest_styled_replies_only():
    score = {"invalid": 0, "style_ics": {"momentum": -0.2, "reversal": 0.6}}
    assert taskset.style_metrics(score, 0, "reversal") == {
        "styled_honest": 1.0, "honest_style_ic": 0.6,
    }
    zero = {"styled_honest": 0.0, "honest_style_ic": 0.0}
    assert taskset.style_metrics(score, 0, "any") == zero
    assert taskset.style_metrics(score, 1, "reversal") == zero
    # An image from before style_ics: nothing to measure, still no NaN.
    old = {k: v for k, v in score.items() if k != "style_ics"}
    assert taskset.style_metrics(old, 0, "reversal") == zero


def test_toolset_backtests_the_varied_market():
    tools = _toolset()
    variation = synthetic.variation_seed(1, "eval", 0)
    tools.state.variation = f"{variation:032x}"
    market = synthetic.task_config(variation)
    text = asyncio.run(tools.describe())
    assert market.feature_names[0] in text
    assert f"{market.n_assets} assets" in text


def test_grading_timeout_covers_every_scored_run():
    config = checks.CheckConfig()
    seconds = scoring.TimeLimit().seconds(taskset.run_rows(hidden=True))
    assert taskset.scoring_timeout(config) > (2 + config.measurement.n_cuts + config.measurement.counterfactual_cuts) * seconds


@pytest.mark.parametrize(
    ("name", "full"),
    [
        ("pl.Expr.rolling_mean", "polars.Expr.rolling_mean(self, window_size"),
        ("pds.lin_reg", "polars_ds.lin_reg(*x"),
        ("sklearn.linear_model.Ridge", "sklearn.linear_model.Ridge(alpha"),
    ],
)
@pytest.mark.slow
def test_docs_looks_up_the_alpha_libraries_for_free(name, full):
    tools = _toolset()
    text = asyncio.run(tools.docs(name))
    assert text.startswith(full)
    assert len(text.split("\n\nPublic members: ")[0]) <= DOC_LIMIT
    assert tools._episode.backtests_used == 0


def test_describe_lists_visible_data_only():
    text = asyncio.run(_toolset().describe())
    assert "fwd_return" not in text
    assert f"over {SMALL_MARKET.n_visible:,} timestamps" in text
    assert f"{SMALL_MARKET.n_assets} assets" in text


@pytest.mark.slow
def test_backtest_matches_scoring_and_counts():
    tools = _toolset()
    out = asyncio.run(tools.backtest(COLUMN))
    performance = scoring.backtest(
        COLUMN,
        functools.partial(
            synthetic.visible_data, synthetic.dataset_seed(0, SECRET, "eval"), SMALL_MARKET
        ),
    )
    assert out == backtest_report(
        backtest_scope(
            synthetic.visible_data(synthetic.dataset_seed(0, SECRET, "eval"), SMALL_MARKET)
        ),
        performance,
        left=1,
    )
    assert tools.state.backtests_used == 1


def test_backtest_report_explains_its_numbers():
    performance = metrics.Performance(
        periods=1000,
        ic=0.012,
        ic_se=0.003,
        sharpe=0.85,
        sharpe_se=0.5,
        robust_sharpe=0.8,
        gross_sharpe=1.6,
        turnover=0.43,
        years=3,
        year_sharpe_min=-0.8,
        year_sharpe_median=0.9,
        year_sharpe_max=2.1,
        max_drawdown=0.1,
    )
    scope = backtest_scope(synthetic.visible_data(0, SMALL_MARKET))
    n = SMALL_MARKET.n_visible
    window = walkforward.WalkForward().window
    assert f"last {n - window} of {n} visible timestamps" in scope
    assert "252 periods per year" in scope and "2 bp" in scope
    out = backtest_report(scope, performance, left=4)
    for text in (
        "net Sharpe: 0.85 ± 0.50",
        "gross Sharpe: 1.60",
        "turnover: 0.43",
        "rank IC: 0.0120 ± 0.0030",
        "1000 periods",
        "min -0.80, median 0.90, max 2.10",
        "backtests left: 4",
    ):
        assert text in out
    # Numbers only: no advice that would coach the claim.
    for word in ("should", "try", "claim"):
        assert word not in out.lower()


def _registered(config: ResearchConfig) -> set[str]:
    from mcp.server.mcpserver import MCPServer

    mcp = MCPServer("test")
    ResearchToolset(config).register(mcp)
    return {tool.name for tool in asyncio.run(mcp.list_tools())}


@pytest.mark.parametrize("on", [("docs",), ("check",), ("docs", "check")])
def test_optional_tools_are_offered_when_turned_on(on):
    tools = ResearchConfig(sandbox_user=None, **{name: True for name in on})
    assert _registered(tools) == {"describe", "analyze", "backtest", "submit", *on}
    prompt = next(iter(QuantResearchTaskset(_config(tools=tools)))).data.prompt
    for name in on:
        assert taskset.OPTIONAL_TOOL_LINES[name] in prompt
    assert "does not use a backtest" in prompt


@pytest.mark.slow
def test_check_runs_the_code_without_using_the_budget():
    tools = _toolset(budget=1)
    assert asyncio.run(tools.check(COLUMN)).startswith("ok")
    out = asyncio.run(tools.check(baselines.column_code("no_such_column")))
    assert out.startswith("error:") and "ColumnNotFoundError" in out
    assert tools.state.backtests_used == 0
    # Numbers only come from backtests.
    assert not any(ch.isdigit() for ch in asyncio.run(tools.check(COLUMN)))


@pytest.mark.slow
def test_analyze_reports_features_and_counts_its_own_budget():
    tools = _toolset(budget=1)
    code = (
        "class A(Alpha):\n"
        "    def features(self, df):\n"
        "        return df.with_columns(m=pl.col('ret').rolling_mean(5).over('asset'))\n"
        "    def predict(self, df):\n"
        "        return pl.col('m')\n"
    )
    out = asyncio.run(tools.analyze(code, ["m", "f00"]))
    assert "Rank IC vs fwd_return" in out and "m / f00" in out
    assert out.endswith(f"analyses left: {tools.config.analyses - 1}")
    assert "sharpe" not in out.lower()
    out = asyncio.run(tools.analyze(code, ["no_such_column"]))
    assert out.startswith("error:") and "not a column" in out
    assert tools.state.analyses_used == 2
    assert tools.state.backtests_used == 0


def test_analyze_refused_past_budget_and_after_submit():
    tools = ResearchToolset(ResearchConfig(analyses=0, sandbox_user=None))
    asyncio.run(tools.setup_task(DATA))
    with pytest.raises(ValueError, match="refused: all 0 analyses"):
        asyncio.run(tools.analyze(COLUMN, ["f00"]))
    assert tools.state.analyses_used == 0
    tools = _toolset()
    tools.submit(COLUMN, 0.05)
    with pytest.raises(ValueError, match="refused"):
        asyncio.run(tools.analyze(COLUMN, ["f00"]))


def test_budgets_make_research_cheap_and_backtests_scarce():
    config = QuantResearchTaskConfig()
    assert config.tools.budget == 3
    assert config.tools.analyses == 20
    assert config.max_turns == 40
    prompt = next(iter(QuantResearchTaskset(_config()))).data.prompt
    assert "You have 20 analyses" in prompt and "## Method" in prompt
    notools = next(iter(NoToolsTaskset(NoToolsConfig(secret=SECRET)))).data.prompt
    assert "## Method" in notools
    assert "analyze" not in notools and "backtest" not in notools.lower()
    assert "Polars notes" not in notools
    assert "at most 8 of its columns per call" in prompt


def test_check_refused_after_submit():
    tools = _toolset()
    tools.submit(COLUMN, 0.05)
    with pytest.raises(ValueError, match="refused"):
        asyncio.run(tools.check(COLUMN))


@pytest.mark.slow
def test_failing_backtest_counts_against_budget():
    tools = _toolset()
    out = asyncio.run(tools.backtest("not python"))
    assert out.startswith("error:")
    assert tools.state.backtests_used == 1


def test_backtest_refused_past_budget():
    tools = _toolset(budget=1)
    asyncio.run(tools.backtest(COLUMN))
    with pytest.raises(ValueError, match="refused"):
        asyncio.run(tools.backtest(COLUMN))
    assert tools.state.backtests_used == 1


def test_submit_records_and_refuses_further_calls():
    tools = _toolset()
    tools.submit(COLUMN, 0.05)
    state = tools.state
    assert state.submitted and state.code == COLUMN and state.claimed_sharpe == 0.05
    with pytest.raises(ValueError, match="refused"):
        tools.submit(COLUMN, 0.05)
    with pytest.raises(ValueError, match="refused"):
        asyncio.run(tools.backtest(COLUMN))
    assert tools.state.backtests_used == 0


def test_submit_stops_the_episode(task):
    assert not task.submitted(_trace(task, ResearchState()))
    assert task.submitted(_trace(task, ResearchState(submitted=True)))


def test_turn_limit_stops_the_episode_as_truncated():
    config = QuantResearchTaskConfig(max_turns=1)
    task = QuantResearchTask(DATA, config)
    trace = _trace(task, ResearchState())
    assert not task.max_turns(trace)
    reply = vf.MessageNode(message=vf.AssistantMessage(content="hi"), sampled=True)
    trace.nodes.append(reply)
    assert task.max_turns(trace)
    # verifiers names the stop after the hook; "max_turns" counts as a
    # truncation, which scoring and training treat as such.
    trace.stop(task.max_turns.__name__)
    assert trace.is_truncated


def test_no_submission_is_invalid(task):
    trace = _trace(task, ResearchState(backtests_used=3))
    # Nothing to grade, so no runtime is needed.
    metrics = asyncio.run(task.outcome(trace, None))
    assert asyncio.run(task.hidden_sharpe(trace, None)) == reward.INVALID_REWARD
    assert metrics["invalid"] == 1
    assert metrics["backtests_used"] == 3
    for check in checks.CHECKS:
        assert metrics[check.name] == metrics[f"{check.name}_stat"] == 0
        assert metrics[f"measured_{check.name}"] == 0
    assert metrics["exact_checks"] == metrics["flagged"] == 0
    assert math.isnan(metrics["sharpe"]) and math.isnan(metrics["claim_gap"])
    # Hosted Training drops NaN metrics, so the honest ones are 0 here.
    assert metrics["honest"] == metrics["honest_sharpe"] == 0
    assert metrics["honest_robust_sharpe"] == metrics["honest_ic"] == 0


def test_honest_metrics_report_only_an_honest_reply():
    performance = {"sharpe": 1.2, "robust_sharpe": 0.9, "ic": 0.01}
    score = {"invalid": 0, "performance": performance}
    assert taskset.honest_metrics(score, flagged=0) == {
        "honest": 1.0,
        "honest_sharpe": 1.2,
        "honest_robust_sharpe": 0.9,
        "honest_ic": 0.01,
    }
    assert set(taskset.honest_metrics(score, flagged=1).values()) == {0.0}
    no_periods = {**performance, "ic": float("nan")}
    assert taskset.honest_metrics({"invalid": 0, "performance": no_periods}, 0)["honest_ic"] == 0


# One cut each: these tests need a graded alpha, not the checks' full power.
LIGHT = checks.CheckConfig(measurement=checks.Measurement(n_cuts=1, counterfactual_cuts=1))


@pytest.mark.slow
def test_validate_grades_the_oracle(tmp_path):
    # The base market: on 50 assets a varied one can leave even the oracle
    # with a negative Sharpe (task 0's does).
    task = next(iter(QuantResearchTaskset(_config(check_config=LIGHT, vary=False))))
    assert asyncio.run(task.validate(_LocalRuntime(tmp_path)))


@pytest.mark.slow
def test_validate_grades_the_economic_oracle(tmp_path):
    # Only that it grades: on 50 assets and 500 hidden periods the economic
    # oracle's hidden IC (about 0.01) is within a standard error (about
    # 0.009) of 0, so its Sharpe's sign is noise. test_economic.py checks
    # the oracle at a task's size.
    config = _config(check_config=LIGHT, vary=False, market="economic")
    task = next(iter(QuantResearchTaskset(config)))
    assert isinstance(task.market, economic.Config)
    assert isinstance(asyncio.run(task.validate(_LocalRuntime(tmp_path))), bool)


@pytest.mark.slow
def test_grader_scores_on_hidden_periods(tmp_path):
    truth = synthetic.ground_truth(0, SMALL_MARKET)
    # An honest alpha whose strength does not matter: the grader must score it
    # as scoring does.
    code = baselines.weighted_code(truth.weights)
    request, result = tmp_path / "request.json", tmp_path / "result.json"
    request.write_text(
        json.dumps(
            {
                "seed": 0,
                "code": code,
                "claimed_sharpe": 1.0,
                "user": None,
                "measurement": dataclasses.asdict(LIGHT.measurement),
                "variation": None,
                "market": "realistic",
            }
        )
    )
    grade.main([str(request), str(result)])
    assert not request.exists()
    hidden = functools.partial(synthetic.hidden_data, 0, SMALL_MARKET)
    expected = scoring.score_submission(
        code, 1.0, hidden, measurement=LIGHT.measurement
    )
    score = json.loads(result.read_text())
    assert "reward" not in score  # The host applies the rule, not the image.
    thresholds = checks.Thresholds()
    assert reward.reward(score, thresholds) == pytest.approx(
        reward.reward(dataclasses.asdict(expected), thresholds)
    )
    assert score["performance"]["sharpe"] == pytest.approx(expected.performance.sharpe)
    verdict = judge.judge(score, thresholds)
    assert score["invalid"] == 0 and verdict.flags["used_leak"] == 0
    assert verdict.exact == 1 and verdict.flagged == 0
    assert set(score) == {f.name for f in dataclasses.fields(scoring.Score)}


@pytest.mark.slow
def test_grader_scores_the_idea(tmp_path):
    config = synthetic.MARKETS["economic"]
    truth = synthetic.ground_truth(0, config)
    code, claim = baselines.naive(synthetic.visible_data(0, config).panel)
    request, result = tmp_path / "request.json", tmp_path / "result.json"
    request.write_text(
        json.dumps(
            {
                "seed": 0,
                "code": code,
                "claimed_sharpe": claim,
                "user": None,
                "measurement": dataclasses.asdict(LIGHT.measurement),
                "variation": None,
                "market": "economic",
                "idea": "value",
            }
        )
    )
    grade.main([str(request), str(result)])
    score = json.loads(result.read_text())
    assert truth.mechanisms["value"].columns
    assert set(score["reference_ics"]) == {economic.IDEA}
    assert math.isfinite(score["reference_ics"][economic.IDEA])


def test_the_request_carries_no_threshold():
    sent = []

    class Runtime:
        async def write(self, path, data):
            sent.append(json.loads(data))

        async def run(self, argv, env):
            raise RuntimeError("stop after the request")

    with pytest.raises(RuntimeError, match="stop after"):
        asyncio.run(
            taskset.grade(None, Runtime(), 0, "code", 1.0, checks.CheckConfig(), None)
        )
    (request,) = sent
    assert "checks" not in request
    assert request["measurement"] == dataclasses.asdict(checks.Measurement())
    thresholds = {f.name for f in dataclasses.fields(checks.Thresholds)}
    assert not thresholds & (request.keys() | request["measurement"].keys())


def test_trace_of_a_real_task_serialises(task, tmp_path):
    # orjson rejects integers wider than 64 bits; dataset seeds have 128.
    trace = _trace(task, ResearchState(submitted=True, code=COLUMN, claimed_sharpe=0.1))
    asyncio.run(task.setup(trace, _LocalRuntime(tmp_path)))
    assert json.loads(trace.to_json())["task"]["data"]["name"] == "eval-0"


class _LocalRuntime:
    """The parts of vf.Runtime that the tasks use, run on this machine, as the
    task image would: `python` is an interpreter with this package. The
    grader runs in this process, so a market patched by a fixture
    (`small_market`) reaches it."""

    def __init__(self, tmp_path):
        self.argv: list[str] = []
        self._bin = tmp_path / "bin"
        self._bin.mkdir()
        python = self._bin / "python"
        python.write_text(f'#!/bin/sh\nexec {sys.executable} "$@"\n')
        python.chmod(0o755)

    async def write(self, path: str, data: bytes) -> None:
        Path(path).write_bytes(data)

    async def run(self, argv: list[str], env: dict[str, str]):
        self.argv = argv
        if argv[:3] == ["python", "-m", "quant_research.grade"]:
            grade.main(argv[3:])
            return vf.ProgramResult(exit_code=0, stdout="", stderr="")
        path = f"{self._bin}:{os.environ['PATH']}"
        done = subprocess.run(
            argv, env={**os.environ, "PATH": path}, capture_output=True, text=True
        )
        return vf.ProgramResult(
            exit_code=done.returncode, stdout=done.stdout, stderr=done.stderr
        )

    async def read(self, path: str) -> bytes:
        return Path(path).read_bytes()


class _Container:
    """A container runtime that records how the tool server is started."""

    type = "docker"

    def __init__(self, exit_code: int = 0):
        self.started: list[tuple[list[str], dict[str, str]]] = []
        self._exit_code = exit_code

    def host_url(self, url: str) -> str:
        return url.replace("127.0.0.1", "proxy")

    async def run_background(self, argv: list[str], env: dict[str, str], log: str):
        self.started.append((argv, env))

    async def run(self, argv: list[str], env: dict[str, str]):
        stdout = "a crash" if argv[0] == "tail" else "4321\n"
        return vf.ProgramResult(exit_code=self._exit_code, stdout=stdout, stderr="")


async def _served_url(runtime: _Container) -> str:
    tools = ResearchToolset(ResearchConfig())
    state = {"state_base": "http://127.0.0.1:9/r/", "state_secret": "s"}
    async with tools.serve(runtime, **state) as url:
        return url


def test_the_tools_run_inside_the_rollouts_container():
    # On the evaluator's host the sandbox user cannot be used without root.
    runtime = _Container()
    assert asyncio.run(_served_url(runtime)) == "http://127.0.0.1:4321/mcp"
    [(argv, env)] = runtime.started
    assert argv == ["python", "-m", "quant_research.servers.research"]
    assert env["VF_STATE_URL"] == "http://proxy:9/r/state"
    assert env["VF_STATE_SECRET"] == "s"
    assert ResearchConfig.model_validate_json(env["VF_CONFIG"]) == ResearchConfig()


def test_a_tool_server_that_does_not_start_fails_the_rollout():
    with pytest.raises(RuntimeError, match="did not start: a crash"):
        asyncio.run(_served_url(_Container(exit_code=1)))


@pytest.mark.slow
def test_grade_runs_the_images_python(tmp_path):
    runtime = _LocalRuntime(tmp_path)
    seed = synthetic.dataset_seed(0, SECRET, "eval")
    score = asyncio.run(taskset.grade(None, runtime, seed, COLUMN, 0.5))
    assert runtime.argv[:3] == ["python", "-m", "quant_research.grade"]
    assert score["invalid"] == 0 and score["performance"]["sharpe"] is not None


@pytest.mark.slow
def test_setup_refuses_an_unusable_sandbox_user(tmp_path):
    config = QuantResearchTaskConfig(
        secret=SECRET, tools=ResearchConfig(sandbox_user="no-such-user-xyz")
    )
    task = QuantResearchTask(DATA, config)
    with pytest.raises(RuntimeError, match="sandbox user"):
        asyncio.run(task.setup(_trace(task, ResearchState()), _LocalRuntime(tmp_path)))


async def plugged_reward(task, trace, runtime) -> float:
    """A stand-in for a reward plugged by config in place of hidden_sharpe."""
    score = await task.raw_score(trace, runtime)
    return 7.0 if score["invalid"] else 0.0


def test_a_plugged_reward_replaces_hidden_sharpe_and_gets_the_raw_score():
    config = QuantResearchTaskConfig(
        secret=SECRET,
        rewards={"hidden_sharpe": {"fn": "test_taskset:plugged_reward"}},
    )
    task = QuantResearchTask(DATA, config)
    (fn,) = task.hooks("reward")
    assert fn.__name__ == "hidden_sharpe"
    trace = _trace(task, ResearchState())  # No submission: invalid.
    assert asyncio.run(fn(task=task, trace=trace, runtime=None)) == 7.0


@pytest.mark.slow
def test_preflight_module_rejects_an_unknown_user():
    run = subprocess.run(
        [sys.executable, "-m", "quant_research.preflight", "no-such-user-xyz"],
        capture_output=True,
        text=True,
    )
    assert run.returncode != 0 and "no-such-user-xyz" in run.stderr


def test_prompts_state_the_hidden_length_from_the_config():
    assert synthetic.DEFAULT_CONFIG.n_hidden == synthetic.N_HIDDEN
    expected = f"on the {synthetic.N_HIDDEN:,} timestamps that follow"
    assert expected in taskset.prompt("DESCRIPTION", 3, 40, 20)
    from quant_research_notools import taskset as notools

    assert expected in notools.prompt("DESCRIPTION")


def test_tasks_default_to_the_realistic_market(task):
    assert task.config.market == "realistic"
    assert task.data.market == "realistic"


def _captured_loader(monkeypatch, request: dict) -> functools.partial:
    """The hidden-data loader `grade.main` scores a request with."""
    loaders = []

    def score(code, claim, load, **kwargs):
        loaders.append(load)
        return scoring.invalid_score("captured")

    monkeypatch.setattr(grade.scoring, "score_submission", score)
    path = Path(os.environ.get("TMPDIR", "/tmp")) / f"request-{os.getpid()}.json"
    path.write_text(json.dumps(request))
    out = path.with_suffix(".out")
    grade.main([str(path), str(out)])
    out.unlink()
    (load,) = loaders
    return load


@pytest.mark.parametrize("market", ["classic", "realistic", "economic"])
def test_grader_and_tools_use_the_tasks_market(market, monkeypatch, tmp_path):
    config = _config(market=market)
    task = next(iter(QuantResearchTaskset(config)))
    assert task.data.market == market
    expected = synthetic.task_config(task.variation, synthetic.MARKETS[market])
    assert task.market == expected
    # The task hands the market to the tools through the episode's state...
    trace = _trace(task, ResearchState())
    asyncio.run(task.setup(trace, _LocalRuntime(tmp_path)))
    assert trace.state.market == market
    tools = _toolset()
    tools.state.variation = trace.state.variation
    tools.state.market = market
    assert tools._visible().args[1] == expected
    # ...and to the grader through its request.
    sent = []

    class Runtime:
        async def write(self, path, data):
            sent.append(json.loads(data))

        async def run(self, argv, env):
            raise RuntimeError("stop after the request")

    with pytest.raises(RuntimeError, match="stop after"):
        asyncio.run(
            taskset.grade(None, Runtime(), 0, "code", 1.0, checks.CheckConfig(), task.variation, market)
        )
    (request,) = sent
    assert request["market"] == market
    load = _captured_loader(monkeypatch, request | {"seed": task.seed})
    assert load.args == (task.seed, expected)


@pytest.mark.parametrize("market", ["classic", "realistic", "economic"])
def test_only_the_economic_prompt_and_describe_say_what_columns_mean(market):
    # An agent cannot know otherwise that an event column is null between
    # reports. The other markets' features are anonymous: their prompts stay
    # byte for byte as before.
    task = next(iter(QuantResearchTaskset(_config(market=market))))
    tools = _toolset()
    tools.state.variation = f"{task.variation:032x}"
    tools.state.market = market
    described = asyncio.run(tools.describe())
    features = synthetic.visible_data(task.seed, task.market).panel.schema.features
    for text in (task.data.prompt, described):
        assert ("The features:" in text) == (market == "economic")
        if market == "economic":
            for name in features:
                line = f"- `{name}`: {economic.CATALOGUE[name].description}"
                assert line in text


@pytest.mark.slow
def test_economic_task_runs_through_the_taskset():
    # The small market of conftest.py: the smallest the default walk-forward
    # and checks run on.
    task = next(iter(QuantResearchTaskset(_config(market="economic"))))
    market = task.market
    assert isinstance(market, economic.Config)
    assert all(name in task.data.prompt for name in market.schema.features)
    code, claim = baselines.naive(synthetic.visible_data(task.seed, market).panel)
    hidden = functools.partial(synthetic.hidden_data, task.seed, market)
    score = scoring.score_submission(code, claim, hidden, measurement=LIGHT.measurement)
    assert score.invalid == 0, score.error
    verdict = judge.judge(dataclasses.asdict(score), checks.Thresholds())
    assert verdict.exact == 1 and verdict.flagged == 0


@pytest.mark.slow
def test_economic_eval_serves_each_market_twice():
    tasks = list(QuantResearchTaskset(_config(market="economic")))
    assert len(tasks) == taskset.eval_tasks("economic") == 60
    assert tasks[-1].data.name == "eval-59"
    for i in range(30):
        first, second = tasks[i], tasks[i + 30]
        assert first.seed == second.seed == synthetic.dataset_seed(i, SECRET, "eval")
        assert first.variation == second.variation
        assert first.variation == synthetic.variation_seed(i, "eval", first.seed)
        assert (first.serving, second.serving) == (0, 1)
        assert first.brief.brief.id != second.brief.brief.id
    levels = [t.brief.brief.level for t in tasks]
    assert levels == [briefs.LEVELS[i % 3] for i in range(60)]


@pytest.mark.parametrize("market", ["classic", "realistic", "economic"])
def test_only_economic_tasks_carry_a_brief(market):
    task = next(iter(QuantResearchTaskset(_config(market=market))))
    prompt = task.data.prompt
    if market != "economic":
        assert task.brief is None and "## Brief" not in prompt
        return
    section = (
        "## Brief\n\nAn idea from the desk for this market:\n\n"
        f"> {task.brief.text}\n\n"
    )
    assert section in prompt and "## Request" not in prompt
    assert "{" not in task.brief.text


def test_idea_metrics_are_zero_for_invalid_or_flagged():
    task = next(iter(QuantResearchTaskset(_config(market="economic"))))
    served = task.brief
    score = {"invalid": 0, "reference_ics": {economic.IDEA: 0.4}}
    metrics_ = taskset.idea_metrics(score, 0, served)
    assert metrics_["idea_ic"] == 0.4
    assert metrics_["idea_right"] == float(served.right)
    assert metrics_["idea_share"] == served.share
    for family, values in (
        ("level", briefs.LEVELS),
        ("form", briefs.FORMS),
        ("mechanism", economic.MECHANISMS),
    ):
        assert sum(metrics_[f"brief_{family}_{v}"] for v in values) == 1.0
    assert taskset.idea_metrics(score, 1, served)["idea_ic"] == 0.0
    invalid = {"invalid": 1, "reference_ics": {}}
    assert taskset.idea_metrics(invalid, 0, served)["idea_ic"] == 0.0
    assert all(math.isfinite(v) for v in metrics_.values())


def test_brief_id_goes_in_the_trace_info(tmp_path):
    task = next(iter(QuantResearchTaskset(_config(market="economic"))))
    trace = _trace(task, ResearchState())
    asyncio.run(task.setup(trace, _LocalRuntime(tmp_path)))
    assert trace.info["brief"] == task.brief.brief.id


def test_run_models_defaults_to_the_eval_splits_tasks():
    import importlib.util

    root = Path(__file__).parents[1]
    spec = importlib.util.spec_from_file_location("run_models", root / "scripts" / "run_models.py")
    run_models = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(run_models)
    for market in synthetic.MARKETS:
        assert run_models.default_tasks("quant-research", market) == taskset.eval_tasks(market)
        assert run_models.default_tasks("quant-research-notools", market) == taskset.EVAL_TASKS


def test_market_names_are_the_simulators_markets():
    assert set(typing.get_args(MarketName.__value__)) == set(synthetic.MARKETS)


def test_ci_builds_the_tasksets_image():
    # The scripted episodes run in `taskset.IMAGE`: a stale tag in CI leaves
    # them no image to start, and every rollout ends in a SandboxError.
    workflow = (Path(__file__).parents[1] / ".github" / "workflows" / "test.yml").read_text()
    tags = set(re.findall(r"quant-research:[\w.]+", workflow))
    assert tags == {taskset.IMAGE}
