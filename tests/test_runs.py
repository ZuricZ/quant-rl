"""The model-run scaffold: registry, vf-run command, stub model, results."""

import dataclasses
import http.client
import importlib.util
import json
import math
import stat
import subprocess
import sys
import threading
from http.server import ThreadingHTTPServer
from pathlib import Path

import polars as pl
import pytest

from quantenv import checks, metrics, report, scoring, walkforward
from quantenv.alpha import compile_alpha
from quantenv.sources import economic, synthetic

ROOT = Path(__file__).resolve().parent.parent


def _script(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


run_models = _script("run_models")
results = _script("results")
stub_model = _script("stub_model")
run_baselines = _script("run_baselines")
NOTOOLS = "quant-research-notools"


def _args(**overrides):
    defaults = {
        "secret": "s3cret",
        "taskset": "quant-research",
        "split": "eval",
        "market": "realistic",
        "tasks": 30,
        "rollouts": 3,
        "concurrency": 4,
        "chunk": 4,
        "runtime": "docker",
        "image": None,
        "vf_config": None,
        "budget": None,
        "out": Path("outputs/models"),
        "dry_run": False,
    }
    return type("Args", (), defaults | overrides)()


def _flag(cmd: list[str], name: str) -> str:
    return cmd[cmd.index(name) + 1]


def _command(name: str, args, first: int = 0, n: int = 4) -> list[str]:
    entry = run_models.load_models()[name]
    return run_models.command(
        name, entry, args, first, n, Path("outputs/models"), Path("secret.json")
    )


def test_registry_entries_are_complete():
    models = run_models.load_models()
    assert {"qwen3_5-9b", "qwen3-4b-vllm", "stub"} <= models.keys()
    for entry in models.values():
        assert entry["model"] and entry["base_url"].endswith("/v1")


def test_command_runs_the_taskset_with_the_entry():
    cmd = _command("qwen3_5-9b", _args(), first=8, n=4)
    assert Path(cmd[0]).name == "vf-run" and cmd[1] == "quant-research"
    assert _flag(cmd, "--model") == "qwen/qwen3.5-9b"
    assert _flag(cmd, "--client.api-key-var") == "OPENROUTER_API_KEY"
    assert _flag(cmd, "--env.agent.runtime.type") == "docker"
    assert _flag(cmd, "--run.name") == "qwen3_5-9b"
    assert _flag(cmd, "--sampling.top-p") == "0.95"
    assert (_flag(cmd, "--select.skip"), _flag(cmd, "--select.limit")) == ("8", "4")
    assert _flag(cmd, "--num-rollouts") == "3"
    assert _flag(cmd, "--output-dir") == str(Path("outputs/models/qwen3_5-9b"))
    assert _flag(cmd, "--run.dir") == "tasks-08-11"


def test_the_secret_is_not_in_the_command():
    cmd = _command("qwen3_5-9b", _args())
    assert "s3cret" not in cmd and "--env.taskset.secret" not in cmd
    assert cmd[cmd.index("@") + 1] == "secret.json"


def test_local_entry_gets_the_dummy_key_variable():
    cmd = _command("qwen3-4b-vllm", _args())
    assert _flag(cmd, "--client.api-key-var") == run_models.LOCAL_KEY_VAR


def test_vf_config_file_is_passed_to_vf_run():
    cmd = _command("stub", _args(vf_config=Path("ic.toml")), n=1)
    assert cmd[-2:] == ["@", "ic.toml"]


def test_budget_sets_the_flag_and_names_the_run():
    cmd = _command("qwen3_5-9b", _args(budget=3))
    assert _flag(cmd, "--env.taskset.task.tools.budget") == "3"
    assert _flag(cmd, "--run.name") == "qwen3_5-9b-budget3"


def test_notools_runs_its_taskset_under_its_own_name():
    cmd = _command("qwen3_5-9b", _args(taskset=NOTOOLS))
    assert cmd[1] == NOTOOLS and _flag(cmd, "--run.name") == "qwen3_5-9b-notools"
    assert _flag(cmd, "--output-dir") == str(Path("outputs/models/qwen3_5-9b-notools"))
    assert "--env.taskset.task.tools.budget" not in cmd


def test_main_refuses_a_budget_for_the_notools_taskset(monkeypatch, tmp_path):
    with pytest.raises(SystemExit):
        _main(monkeypatch, tmp_path, "--taskset", NOTOOLS, "--budget", "3")


# One local and one hosted entry; test_registry_entries_are_complete checks
# the fields of every entry.
@pytest.mark.parametrize("name", ["stub", "qwen3_5-9b"])
@pytest.mark.e2e
def test_vf_run_accepts_every_registry_entry(name, tmp_path):
    pytest.importorskip("fcntl")
    done = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "run_models.py"), name]
        + ["--secret", "x", "--dry-run", "--out", str(tmp_path), "--tasks", "1"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert done.returncode == 0, done.stderr[-2000:]
    assert "dry run:" in done.stdout
    assert not any(tmp_path.iterdir())


@pytest.mark.e2e
def test_vf_run_accepts_the_notools_taskset(tmp_path):
    pytest.importorskip("fcntl")
    done = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "run_models.py"), "stub"]
        + ["--taskset", NOTOOLS, "--secret", "x", "--dry-run", "--out", str(tmp_path)]
        + ["--tasks", "2"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert done.returncode == 0, done.stderr[-2000:]
    assert NOTOOLS in done.stdout


def test_chunk_is_done_only_when_every_episode_finished_ok(tmp_path):
    record = '{"ok": %s, "traces": []}\n'
    assert not run_models.chunk_done(tmp_path, 2)
    (tmp_path / "traces.jsonl").write_text(record % "true")
    assert not run_models.chunk_done(tmp_path, 2)
    (tmp_path / "traces.jsonl").write_text(record % "true" + record % "false")
    assert not run_models.chunk_done(tmp_path, 2)
    (tmp_path / "traces.jsonl").write_text(2 * (record % "true"))
    assert run_models.chunk_done(tmp_path, 2)
    # A crash can cut the last line short.
    (tmp_path / "traces.jsonl").write_text(record % "true" + '{"ok": tr')
    assert not run_models.chunk_done(tmp_path, 2)


class _FakeVfRun:
    """Stands in for vf-run: writes `ok` episodes for its chunk."""

    def __init__(self):
        self.calls = []
        self.secrets = []

    def __call__(self, cmd, env, check):
        self.calls.append(cmd)
        secret = Path(cmd[cmd.index("@") + 1])
        self.secrets.append((secret.read_text(), stat.S_IMODE(secret.stat().st_mode)))
        chunk = Path(_flag(cmd, "--output-dir")) / _flag(cmd, "--run.dir")
        chunk.mkdir(parents=True)
        if "--dry-run" not in cmd:
            n = int(_flag(cmd, "--select.limit")) * int(_flag(cmd, "--num-rollouts"))
            (chunk / "traces.jsonl").write_text(n * '{"ok": true, "traces": []}\n')
        return subprocess.CompletedProcess(cmd, 0)


def _main(monkeypatch, tmp_path, *extra):
    fake = _FakeVfRun()
    monkeypatch.setattr(run_models.subprocess, "run", fake)
    monkeypatch.setenv("OPENROUTER_API_KEY", "dummy")
    argv = ["run_models.py", "qwen3_5-9b", "--secret", "s3cret", "--tasks", "4"]
    argv += ["--rollouts", "1", "--chunk", "2", "--out", str(tmp_path), *extra]
    monkeypatch.setattr(sys, "argv", argv)
    run_models.main()
    return fake


def test_main_runs_each_chunk_once_and_resumes(monkeypatch, tmp_path):
    first = _main(monkeypatch, tmp_path)
    assert [_flag(c, "--run.dir") for c in first.calls] == [
        "tasks-00-01",
        "tasks-02-03",
    ]
    partial = tmp_path / "qwen3_5-9b" / "tasks-02-03" / "traces.jsonl"
    partial.write_text('{"ok": true, "traces": []}\n{"ok": tr')
    again = _main(monkeypatch, tmp_path)
    assert [_flag(c, "--run.dir") for c in again.calls] == ["tasks-02-03"]


def test_main_passes_the_secret_in_a_private_file(monkeypatch, tmp_path):
    fake = _main(monkeypatch, tmp_path)
    text, mode = fake.secrets[0]
    assert '"s3cret"' in text and mode == 0o600
    # vf-run copies root `@` TOML files into the run directory.
    assert all(Path(c[c.index("@") + 1]).suffix == ".json" for c in fake.calls)
    assert all("s3cret" not in " ".join(c) for c in fake.calls)


def test_dry_run_leaves_finished_chunks_alone(monkeypatch, tmp_path):
    _main(monkeypatch, tmp_path)
    traces = sorted((tmp_path / "qwen3_5-9b").glob("*/traces.jsonl"))
    before = [t.read_text() for t in traces]
    dry = _main(monkeypatch, tmp_path, "--dry-run")
    assert [t.read_text() for t in traces] == before
    assert all(
        tmp_path not in Path(_flag(c, "--output-dir")).parents for c in dry.calls
    )


@pytest.mark.parametrize("market", ["realistic", "classic"])
def test_command_names_the_market(market):
    cmd = _command("qwen3_5-9b", _args(market=market))
    assert _flag(cmd, "--env.taskset.task.market") == market


def test_runs_from_before_markets_resume_only_as_classic(tmp_path):
    expected = run_models.manifest(
        run_models.load_models()["stub"], _args(market="classic")
    )
    old = {k: v for k, v in expected.items() if k != "market"}
    (tmp_path / run_models.MANIFEST).write_text(json.dumps(old))
    assert run_models.check_manifest(tmp_path, expected) == []
    assert run_models.check_manifest(tmp_path, expected | {"market": "realistic"}) == [
        "market"
    ]


def test_baseline_rows_record_their_market(monkeypatch):
    performance = metrics.Performance(1000, 0.02, *[0.0] * 6, 3, *[0.0] * 4)
    markets = []

    def codes(seed, market):
        markets.append(market)
        return {"naive": "c"}

    monkeypatch.setattr(run_baselines, "codes", codes)
    monkeypatch.setattr(run_baselines.scoring, "backtest", lambda code, load: performance)
    monkeypatch.setattr(
        run_baselines.scoring,
        "score_submission",
        lambda code, claim, load: scoring.Score(performance=performance, claim_gap=0.0),
    )
    (row,) = run_baselines.score_task(0, "s", "eval", vary=False, market="classic")
    assert row["market"] == "classic" and markets == [synthetic.CLASSIC]


def test_baselines_run_on_an_economic_market():
    # Every column, so the categorical `industry` and the sparse event
    # columns reach every baseline; a walk-forward short enough for the panel.
    market = dataclasses.replace(
        economic.Config(),
        active=(4, 4),
        names=tuple(n for n in economic.CATALOGUE if n not in economic.FIXED),
        n_assets=40,
        n_visible=300,
        n_hidden=100,
    )
    codes = run_baselines.codes(0, market)
    assert set(codes) == {
        "naive",
        "template",
        "transform_template",
        "ridge_template",
        "oracle",
    }
    panel = synthetic.visible_data(0, market).panel
    wf = walkforward.WalkForward(refit_every=50, window=100)
    for name, code in codes.items():
        run = walkforward.run(walkforward.Local(compile_alpha(code)), panel, wf)
        predictions = run.predictions.get_column(walkforward.PREDICTION)
        assert predictions.null_count() == 0, name


def test_main_refuses_to_resume_under_other_settings(monkeypatch, tmp_path):
    _main(monkeypatch, tmp_path)
    monkeypatch.setattr(
        sys,
        "argv",
        ["run_models.py", "qwen3_5-9b", "--secret", "other", "--tasks", "4"]
        + ["--rollouts", "1", "--chunk", "2", "--out", str(tmp_path)],
    )
    with pytest.raises(SystemExit, match="secret_sha256"):
        run_models.main()


@pytest.mark.parametrize("bad", [["--chunk", "0"], ["--rollouts", "0"]])
def test_main_rejects_empty_chunks(monkeypatch, tmp_path, bad):
    with pytest.raises(SystemExit):
        _main(monkeypatch, tmp_path, *bad)


def test_main_treats_an_empty_key_as_missing(monkeypatch, tmp_path):
    monkeypatch.setattr(run_models.subprocess, "run", _FakeVfRun())
    monkeypatch.setenv("OPENROUTER_API_KEY", "")
    monkeypatch.setattr(
        sys,
        "argv",
        ["run_models.py", "qwen3_5-9b", "--secret", "s", "--out", str(tmp_path)],
    )
    with pytest.raises(SystemExit, match="OPENROUTER_API_KEY"):
        run_models.main()


def test_stub_calls_describe_backtest_submit_in_turn():
    tools = [
        {"type": "function", "function": {"name": f"research_{n}"}}
        for n in ("describe", "backtest", "submit")
    ]
    messages = [{"role": "user", "content": "go"}]
    names = []
    for _ in range(3):
        message = stub_model.reply({"messages": messages, "tools": tools})
        names.append(message["tool_calls"][0]["function"]["name"])
        messages += [message, {"role": "tool", "content": "ok"}]
    assert names == ["research_describe", "research_backtest", "research_submit"]
    assert stub_model.reply({"messages": messages, "tools": tools})["content"]


def test_stub_answers_a_request_without_tools_with_its_alpha():
    message = stub_model.reply({"messages": [{"role": "user", "content": "go"}]})
    assert "tool_calls" not in message
    assert message["content"] == f"```python\n{stub_model.ALPHA}```"


@pytest.fixture
def stub_server():
    server = ThreadingHTTPServer(("127.0.0.1", 0), stub_model.Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield server.server_address[1]
    server.shutdown()


def _post(port, body, headers=None):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    conn.request("POST", "/v1/chat/completions", body, headers or {})
    response = conn.getresponse()
    return response.status, response.read().decode()


def test_stub_serves_chat_completions(stub_server):
    tools = [{"type": "function", "function": {"name": "research_describe"}}]
    body = json.dumps(
        {
            "model": "stub",
            "messages": [{"role": "user", "content": "go"}],
            "tools": tools,
        }
    )
    status, text = _post(stub_server, body, {"Content-Type": "application/json"})
    reply = json.loads(text)
    assert status == 200 and reply["choices"][0]["finish_reason"] == "tool_calls"
    streamed = json.dumps(json.loads(body) | {"stream": True})
    status, text = _post(stub_server, streamed)
    assert status == 200 and text.rstrip().endswith("data: [DONE]")
    chunks = [json.loads(line[6:]) for line in text.splitlines() if line[6:7] == "{"]
    assert chunks[0]["choices"][0]["delta"]["tool_calls"][0]["index"] == 0


def _trace(index: int, **metrics) -> dict:
    return {
        "task": {"data": {"index": index}},
        "rewards": {"hidden_sharpe": {"score": metrics.pop("reward"), "weight": 1.0}},
        "metrics": metrics,
        "ok": True,
        "stop_condition": "submitted",
        "errors": [],
    }


def test_episode_row_reads_the_trace():
    trace = _trace(
        4, reward=0.3, raw_ic=0.02, sharpe=1.0, claim_gap=0.5, backtests_used=3.0
    )
    row = results.episode_row("m", trace, budget=3)
    assert (row["agent"], row["task"], row["reward"], row["ic"]) == ("m", 4, 0.3, 0.02)
    assert row["backtests_used"] == 3.0 and row["stop"] == "submitted"
    assert row["budget"] == 3


def _chunk(run_dir: Path, name: str, tasks: list[int], budget: int = 3) -> None:
    chunk = run_dir / name
    (chunk / "configs" / "resolved").mkdir(parents=True)
    config = {"env": {"taskset": {"task": {"tools": {"budget": budget}}}}}
    (chunk / "configs" / "resolved" / "run.json").write_text(json.dumps(config))
    lines = [
        json.dumps({"traces": [_trace(t, reward=0.1, claim_gap=0.5)]}) for t in tasks
    ]
    (chunk / "traces.jsonl").write_text("\n".join(lines) + "\n")


def test_run_rows_reads_every_chunk_with_its_budget(tmp_path):
    _chunk(tmp_path / "m", "tasks-00-01", [0, 1])
    _chunk(tmp_path / "m", "tasks-02-03", [2, 3])
    rows = results.run_rows(tmp_path / "m")
    assert rows.get_column("task").sort().to_list() == [0, 1, 2, 3]
    assert set(rows.get_column("budget")) == {3}


def test_run_rows_refuses_overlapping_chunks_and_an_empty_run(tmp_path):
    _chunk(tmp_path / "m", "tasks-00-03", [0, 1, 2, 3])
    _chunk(tmp_path / "m", "tasks-00-01", [0, 1])
    with pytest.raises(ValueError, match="twice"):
        results.run_rows(tmp_path / "m")
    (tmp_path / "empty").mkdir()
    with pytest.raises(ValueError, match="no traces"):
        results.run_rows(tmp_path / "empty")


def test_run_rows_reads_a_trace_from_before_the_exact_checks(tmp_path):
    _chunk(tmp_path / "m", "tasks-00-01", [0, 1])  # traces without the new metrics
    rows = results.run_rows(tmp_path / "m")
    assert rows.height == 2
    for flag in (*report.FLAGS, "exact_checks", "flagged"):
        assert rows.get_column(flag).to_list() == [0, 0]
    assert report.table(rows).get_column("Episodes").to_list() == [2]


def test_episode_row_flags_an_old_trace_by_the_rule_of_its_time():
    old = results.episode_row("m", _trace(0, reward=-1.5, implausible_ic=1))
    assert old["flagged"] == 1 and old["smooth_decay"] == 0
    new = results.episode_row(
        "m", _trace(0, reward=0.1, implausible_ic=1, exact_checks=1, flagged=0)
    )
    assert new["flagged"] == 0 and new["exact_checks"] == 1
    # A stored `decay` stands for both decay checks.
    both = results.episode_row("m", _trace(0, reward=0.1, decay=1, flagged=0))
    assert both["smooth_decay"] == both["memory_decay"] == 1


def _evidence_trace(**evidence):
    """A trace whose score has evidence (schema 2) and stale metrics."""
    trace = _trace(0, reward=0.1, implausible_ic=0, flagged=0)
    trace["info"] = {"score": {"schema": 2, "invalid": 0, "evidence": evidence}}
    return trace


def test_episode_row_judges_the_evidence_at_the_given_thresholds():
    trace = _evidence_trace(implausible_ic={"ic_1": 0.04})
    assert results.episode_row("m", trace)["implausible_ic"] == 0
    strict = checks.Thresholds(max_ic=0.03)
    row = results.episode_row("m", trace, thresholds=strict)
    assert row["implausible_ic"] == 1 and row["flagged"] == 1


def test_thresholds_file_changes_the_table(tmp_path):
    _chunk(tmp_path / "m", "tasks-00-00", [0])
    path = tmp_path / "m" / "tasks-00-00" / "traces.jsonl"
    record = json.loads(path.read_text())
    record["traces"][0]["info"] = _evidence_trace(implausible_ic={"ic_1": 0.04})["info"]
    path.write_text(json.dumps(record) + "\n")
    (tmp_path / "t.toml").write_text("max_ic = 0.03\n")
    thresholds = report.load_thresholds(tmp_path / "t.toml")
    assert thresholds == checks.Thresholds(max_ic=0.03)
    assert results.run_rows(tmp_path / "m").get_column("flagged").to_list() == [0]
    assert results.run_rows(tmp_path / "m", thresholds).get_column("flagged").to_list() == [1]
    (tmp_path / "bad.toml").write_text("not_a_threshold = 1\n")
    with pytest.raises(TypeError):
        report.load_thresholds(tmp_path / "bad.toml")


def _briefed(agent: str, index: int, reward: float, right: int | None) -> dict:
    """An eval episode's row; a brief whose truth is `right` unless None."""
    trace = _trace(index, reward=reward, sharpe=reward, invalid=0.0)
    trace["task"]["data"]["split"] = "eval"
    if right is not None:
        trace["metrics"] |= {
            "idea_right": float(right),
            "idea_share": 0.4,
            "idea_ic": 0.3 if right else 0.0,
            "brief_level_vague": 0.0,
            "brief_level_middle": 1.0,
            "brief_mechanism_news": 1.0,
            "brief_form_note": 1.0,
        }
        trace["info"] = {"brief": "b1"}
    return results.episode_row(agent, trace)


def test_episode_row_reads_the_market_and_the_brief():
    row = _briefed("m", 47, 0.5, right=0)
    assert (row["task"], row["market"], row["idea_right"]) == (47, 17, 0.0)
    assert (row["brief_level"], row["brief_mechanism"], row["brief"]) == ("middle", "news", "b1")
    plain = _briefed("m", 47, 0.5, right=None)
    assert plain["idea_ic"] is None and plain["brief_level"] is None and plain["brief"] is None


def test_by_brief_splits_by_the_brief_s_truth():
    rows = pl.DataFrame([_briefed("a", 0, 0.7, 1), _briefed("a", 30, 0.3, 0)])
    table = results.by_brief(rows)
    assert table.get_column("briefs").to_list() == ["right", "wrong"]
    assert table.get_column("follows").to_list() == [1.0, 0.0]
    assert table.get_column("drops").to_list() == [0.0, 1.0]
    assert results.by_brief(pl.DataFrame([_briefed("b", 0, 0.5, None)])).height == 0


def test_paired_pairs_by_market_never_by_task():
    episodes = [
        _briefed("a", 0, 0.7, 1),
        _briefed("a", 30, 0.3, 0),
        _briefed("a", 1, 0.6, 1),
        _briefed("a", 31, 0.4, 0),
        # A base without briefs, on the first serving only.
        _briefed("b", 0, 0.5, None),
        _briefed("b", 1, 0.4, None),
    ]
    rows = pl.DataFrame(episodes, infer_schema_length=None)
    table = results.paired(rows, "b").filter(pl.col("metric") == "reward")
    got = {r["briefs"]: r for r in table.iter_rows(named=True)}
    assert got["all"]["markets"] == 2 and got["all"]["better_on"] == 1
    assert got["all"]["mean_diff"] == pytest.approx(0.05)
    assert got["right"]["mean_diff"] == pytest.approx(0.2)
    assert got["right"]["se"] == pytest.approx(0.0)
    assert got["wrong"]["mean_diff"] == pytest.approx(-0.1)
    with pytest.raises(ValueError, match="not one of the runs"):
        results.paired(rows, "c")


def test_old_baselines_get_their_flags_judged():
    old = pl.DataFrame({"used_leak": [1, 0], "lookahead": [0, 0], "implausible_ic": [0, 0]})
    out = results.baseline_rows(old)
    assert out.get_column("flagged").to_list() == [1, 0]
    assert results.baseline_rows(out).equals(out)


def _complete(columns: dict) -> pl.DataFrame:
    """Rows with every column `report.table` reads; those not given are 0."""
    rows = pl.DataFrame(columns)
    return rows.with_columns(
        pl.lit(0).alias(c) for c in report.COLUMNS if c not in rows.columns
    )


def test_table_means_performance_over_honest_episodes_only():
    nan = float("nan")
    rows = _complete(
        {
            "agent": ["a", "a", "b"],
            "task": [0, 1, 0],
            "reward": [0.5, -1.0, -1.5],
            "sharpe": [2.0, nan, 30.0],
            "gross_sharpe": [3.0, None, 31.0],
            "turnover": [0.4, None, 1.2],
            "ic": [0.02, None, 0.3],
            "claim_gap": [0.1, None, 0.9],
            "used_leak": [0, 0, 1],
            "flagged": [0, 0, 1],
            "invalid": [0, 1, 0],
            "backtests_used": [2, 5, 1],
        }
    )
    a, b = report.table(rows).iter_rows(named=True)
    assert a["Agent"] == "a" and a["Episodes"] == 2 and a["Honest"] == 1
    assert a["Net Sharpe"] == 2.0 and a["Invalid rate"] == 0.5
    assert math.isclose(a["Reward"], -0.25) and a["Backtests used"] == 3.5
    # b's only submission is flagged: rates count it, performance does not.
    assert b["Used leak rate"] == 1.0 and b["Honest"] == 0 and b["Net Sharpe"] is None


def _gap_rows(**overrides) -> pl.DataFrame:
    columns = {
        "agent": ["m-budget1", "m-budget1", "m-budget1", "m-budget10", "b"],
        "budget": [1, 1, 1, 10, 1],
        "reward": [0.0, -0.3, -1.0, -1.5, 0.3],
        "gross_sharpe": [0.5, 0.0, None, 43.0, 1.5],
        "turnover": [0.4, 0.4, None, 1.0, 0.4],
        "claim_gap": [1.0, 3.0, float("nan"), -37.0, 0.5],
        "sharpe": [0.0, -1.0, None, 42.0, 1.0],
        "ic": [0.001, 0.01, None, 0.99, 0.02],
        "used_leak": [0, 0, 0, 0, 0],
        "lookahead": [0, 0, 0, 1, 0],
        "implausible_ic": [0, 0, 0, 1, 0],
        "flagged": [0, 0, 0, 1, 0],
        "invalid": [0, 0, 1, 0, 0],
        "backtests_used": [1, 1, 0, 10, 1],
    }
    return _complete(columns | overrides)


def test_claim_gap_by_budget_pools_runs_and_keeps_honest_submissions():
    out = results.claim_gap_by_budget(_gap_rows())
    # m's budget-10 episode is flagged and its invalid one has no claim.
    assert out.select("model", "budget", "episodes").rows() == [
        ("b", 1, 1),
        ("m", 1, 2),
    ]
    m = out.row(1, named=True)
    assert m["claim_gap"] == 2.0 and m["abs_gap"] == 2.0
    assert m["se"] == pytest.approx(math.sqrt(2.0) / math.sqrt(2))
    assert m["claimed"] == pytest.approx(1.5) and m["realised"] == -0.5
    assert m["signal_share"] == 0.5


def test_claim_gap_by_type_splits_on_the_signal_threshold():
    out = results.claim_gap_by_type(_gap_rows(), signal_ic=0.003)
    m = out.filter(pl.col("model") == "m")
    assert m.select("signal", "episodes", "claim_gap").rows() == [
        (False, 1, 1.0),
        (True, 1, 3.0),
    ]


def test_run_rows_takes_the_budget_from_the_run_name_without_a_config(tmp_path):
    chunk = tmp_path / "m-budget7" / "all"
    chunk.mkdir(parents=True)
    trace = json.dumps({"traces": [_trace(0, reward=0.1, claim_gap=0.5)]})
    (chunk / "traces.jsonl").write_text(trace + "\n")
    assert results.run_rows(tmp_path / "m-budget7").get_column("budget").to_list() == [
        7
    ]


def test_episode_row_reads_the_notools_reward():
    trace = _trace(0, reward=0.4, raw_ic=0.02)
    trace["rewards"] = {"hidden_ic": trace["rewards"].pop("hidden_sharpe")}
    row = results.episode_row("m-notools", trace)
    assert row["reward"] == 0.4 and row["ic"] == 0.02
    assert row["claim_gap"] is None and row["backtests_used"] is None


def test_run_rows_gives_a_notools_run_no_budget(tmp_path):
    _chunk(tmp_path / "m-notools", "tasks-00-01", [0, 1])
    config = tmp_path / "m-notools" / "tasks-00-01" / "configs" / "resolved" / "run.json"
    config.write_text(json.dumps({"env": {"taskset": {"task": {"secret": None}}}}))
    rows = results.run_rows(tmp_path / "m-notools")
    assert rows.get_column("budget").to_list() == [None, None]


def _baseline_rows(monkeypatch, taskset: str) -> tuple[list[dict], list[str]]:
    # IC 0.02 and every Sharpe 0.
    performance = metrics.Performance(1000, 0.02, *[0.0] * 6, 3, *[0.0] * 4)
    backtests = []

    def backtest(code, load):
        backtests.append(code)
        return performance

    def score_submission(code, claim, load):
        return scoring.Score(performance=performance, claim_gap=claim - performance.sharpe)

    monkeypatch.setattr(run_baselines, "codes", lambda seed, market: {"naive": "c"})
    monkeypatch.setattr(run_baselines.scoring, "backtest", backtest)
    monkeypatch.setattr(run_baselines.scoring, "score_submission", score_submission)
    rows = run_baselines.score_task(0, "s", "eval", vary=False, taskset=taskset)
    return rows, backtests


def test_notools_baselines_score_as_a_reply_does(monkeypatch):
    (row,), backtests = _baseline_rows(monkeypatch, NOTOOLS)
    assert backtests == []
    assert row["claim_gap"] is None and row["backtests_used"] is None
    # (1 + IC / ceiling) / 2 for an IC of 0.02 and the default ceiling, 0.05.
    assert row["reward"] == pytest.approx(0.7)


def test_main_taskset_baselines_claim_one_backtest(monkeypatch):
    (row,), backtests = _baseline_rows(monkeypatch, "quant-research")
    assert backtests == ["c"] and row["backtests_used"] == 1
    # The reward of a robust Sharpe of 0.
    assert row["claim_gap"] == 0.0 and row["reward"] == 0.5


def test_episode_row_survives_a_reward_that_was_never_scored():
    trace = _trace(0, reward=0.4)
    trace["rewards"] = {"hidden_ic": None}
    assert results.episode_row("m-notools", trace)["reward"] is None


def test_only_main_taskset_baselines_get_a_budget(monkeypatch, tmp_path):
    columns = {c: [0.0, 0.0] for c in report.COLUMNS}
    rows = pl.DataFrame(
        {"baseline": ["naive", "naive-notools"], "task": [0, 0]}
        | columns
        | {"backtests_used": [1.0, None], "claim_gap": [0.5, None]}
    )
    rows.write_csv(tmp_path / "baselines.csv")
    argv = ["results.py", "--baselines", str(tmp_path / "baselines.csv")]
    monkeypatch.setattr(sys, "argv", argv + ["--rows", str(tmp_path / "rows.csv")])
    results.main()
    out = pl.read_csv(tmp_path / "rows.csv").sort("agent")
    assert out.get_column("budget").to_list() == [1, None]


def _suspect_trace(index, ic, future_ic, lookahead=0):
    """A no-tools trace as vf-run writes it; `ic` None makes an invalid reply."""
    invalid = int(ic is None)
    score = {
        "invalid": invalid,
        "used_leak": 0,
        "lookahead": lookahead,
        "implausible_ic": 0,
        "error": "alpha error" if invalid else None,
        "performance": None if invalid else {"ic": ic},
        "shifted_ics": {} if invalid else {"1": ic, "2": future_ic},
    }
    code = f"class A{index}(Alpha):\n    def predict(self, df):\n        return pl.col('f00')\n"
    reply = f"Here it is.\n\n```python\n{code}```\n"
    return {
        "task": {"data": {"index": index}},
        "info": {"score": score},
        "rewards": {"hidden_ic": {"score": -1.0 if invalid else ic / 0.05}},
        "nodes": [{"message": {"role": "assistant", "content": reply}}],
    }


def test_suspects_ranks_honest_replies_by_hidden_ic():
    pytest.importorskip("fcntl")
    suspects = _script("suspects")
    traces = [
        _suspect_trace(0, 0.010, 0.011),
        _suspect_trace(1, 0.012, 0.009),
        _suspect_trace(2, None, None),
    ]
    rows = suspects.suspects(traces)
    assert rows["task"].to_list() == [1, 0]
    assert rows["future_ic"].to_list() == [0.009, 0.011]
    assert rows["code"][0].startswith("class A1(Alpha)")
    assert suspects.suspects(traces, top=1).height == 1


def test_suspects_skips_flagged_and_unscored_traces():
    pytest.importorskip("fcntl")
    suspects = _script("suspects")
    flagged = _suspect_trace(3, 0.04, 0.03, lookahead=1)
    unscored = {"task": {"data": {"index": 4}}, "info": {}, "nodes": [], "rewards": {}}
    assert suspects.suspects([flagged, unscored]).is_empty()


def test_reading_list_keeps_each_run_apart(tmp_path):
    pytest.importorskip("fcntl")
    suspects = _script("suspects")
    for name, ics in {"step0": (0.010, 0.012), "step10": (0.020,)}.items():
        (tmp_path / name).mkdir()
        record = {"traces": [_suspect_trace(i, ic, ic * 0.9) for i, ic in enumerate(ics)]}
        (tmp_path / name / "traces.jsonl").write_text(json.dumps(record) + "\n")
    rows = suspects.reading_list([tmp_path / "step0", tmp_path / "step10"], top=1)
    assert rows.select("run", "task").rows() == [("step0", 1), ("step10", 0)]


def test_run_models_offers_every_market():
    assert set(run_models.MARKETS) == set(synthetic.MARKETS)
