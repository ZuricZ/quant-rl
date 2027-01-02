"""The guard that pauses a rented VM: when it fires, and when it must not."""

import http.server
import json
import os
import pathlib
import random
import re
import struct
import subprocess
import sys
import threading
import time

import pytest

SELFHOST = pathlib.Path(__file__).parents[1] / "scripts" / "selfhost"
sys.path.insert(0, str(SELFHOST))

import guard  # noqa: E402

INPUTS = 512


def _adapter(path: pathlib.Path, a_scale: float = 1.0, b: float = 1e-4) -> None:
    """Writes a bf16 adapter whose lora_A is `a_scale` times a fresh one."""
    rng = random.Random(0)
    bound = a_scale / INPUTS**0.5
    header, data = {}, b""
    for layer in range(5):
        for ab, shape in (("A", [8, INPUTS]), ("B", [INPUTS, 8])):
            values = [rng.uniform(-bound, bound) if ab == "A" else b for _ in range(8 * INPUTS)]
            raw = b"".join(struct.pack("<f", v)[2:] for v in values)
            header[f"layers.{layer}.q_proj.lora_{ab}.weight"] = {
                "dtype": "BF16",
                "shape": shape,
                "data_offsets": [len(data), len(data) + len(raw)],
            }
            data += raw
    text = json.dumps(header).encode()
    path.write_bytes(struct.pack("<Q", len(text)) + text + data)


def _broadcast(run_dir: pathlib.Path, step: int, **kwargs: float) -> pathlib.Path:
    folder = run_dir / "broadcasts" / f"step_{step}"
    folder.mkdir(parents=True)
    _adapter(folder / "adapter_model.safetensors", **kwargs)
    (folder / ".finished").touch()
    return folder


def _watch(pid: int, run_dir: pathlib.Path, **kwargs: float) -> tuple[str, list[str]]:
    logs = []
    settings = {"since": time.time() - 60, "grace": 0, "stall": 0.5, "poll": 0.05} | kwargs
    return guard.watch(pid, run_dir, log=logs.append, **settings), logs


@pytest.mark.parametrize(
    ("a_scale", "b", "trains"),
    [(1.0, 1e-4, True), (0.013, 1e-4, False), (0.0, 1e-4, False), (1.0, 0.0, False), (float("nan"), 1e-4, False)],
)
def test_only_an_initialised_and_updated_adapter_trains(tmp_path, a_scale, b, trains):
    _adapter(tmp_path / "a.safetensors", a_scale, b)
    health = guard.adapter_health(tmp_path / "a.safetensors")
    assert health.trains is trains
    if trains:
        assert health.a_ratio == pytest.approx(1, abs=0.15)


def test_a_run_that_does_not_learn_is_stopped_at_its_first_trained_adapter(tmp_path):
    _broadcast(tmp_path, 0)
    _broadcast(tmp_path, 1, a_scale=0.01)
    reason, _ = _watch(os.getpid(), tmp_path)
    assert reason.startswith("not learning")


def test_the_untrained_adapter_does_not_count_as_a_check(tmp_path):
    _broadcast(tmp_path, 0)
    reason, logs = _watch(os.getpid(), tmp_path)
    assert reason.startswith("no new training step")
    assert not logs


def test_adapters_of_an_earlier_launch_are_ignored(tmp_path):
    folder = _broadcast(tmp_path, 9, a_scale=0.01)
    os.utime(folder / ".finished", (0, 0))
    assert _watch(os.getpid(), tmp_path)[0].startswith("no new training step")


def test_an_unreadable_adapter_stops_the_run(tmp_path):
    folder = _broadcast(tmp_path, 1)
    (folder / "adapter_model.safetensors").write_bytes(b"\2\0\0\0\0\0\0\0{}")
    assert "cannot check the adapter" in _watch(os.getpid(), tmp_path)[0]


@pytest.fixture
def machine(tmp_path, monkeypatch):
    """A home with a key and a fake `jl` that records its calls."""
    (tmp_path / "bin").mkdir()
    fake = tmp_path / "bin" / "jl"
    fake.write_text(
        '#!/bin/sh\necho "$JL_API_KEY $*" >>"$HOME/calls"\n'
        '[ -e "$HOME/broken" ] && { echo \'{"error": "down"}\'; exit 1; }\n'
        "echo '{\"status\": \"Running\"}'\n"
    )
    fake.chmod(0o755)
    (tmp_path / ".jl_key").write_text("key\n")
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("PATH", f"{tmp_path / 'bin'}:{os.environ['PATH']}")
    monkeypatch.setenv("JL_MACHINE_ID", "7")
    return tmp_path


def _guard(*args: str) -> subprocess.Popen:
    return subprocess.Popen(
        [sys.executable, str(SELFHOST / "guard.py"), *args], stdout=subprocess.PIPE, text=True
    )


def _wait_for(path: pathlib.Path, text: str, seconds: float = 20) -> None:
    deadline = time.monotonic() + seconds
    while not (path.exists() and text in path.read_text()):
        assert time.monotonic() < deadline, f"{text!r} never appeared in {path}"
        time.sleep(0.05)


def test_the_machine_is_paused_after_the_run_ends_and_not_before(machine):
    run = subprocess.Popen(["sleep", "60"])
    watcher = _guard("watch", "--pid", str(run.pid), "--run-dir", str(machine / "run"), "--grace", "0", "--poll", "0.05")
    try:
        time.sleep(1)
        assert not (machine / "calls").exists()
        run.kill()
        _wait_for(machine / "calls", "key pause 7 --yes --json")
    finally:
        run.kill()
        watcher.kill()


def test_a_run_that_does_not_learn_is_paused_and_never_resumed(machine):
    (machine / "run.autoresume").touch()
    watcher = _guard("watch", "--pid", str(os.getpid()), "--run-dir", str(machine / "run"), "--poll", "0.05")
    try:
        time.sleep(1)
        _broadcast(machine / "run", 1, a_scale=0.01)
        _wait_for(machine / "calls", "pause 7")
    finally:
        watcher.kill()
    assert not (machine / "run.autoresume").exists()


def test_a_failed_pause_is_tried_again(machine, monkeypatch):
    monkeypatch.setattr(guard, "KEY_FILE", machine / ".jl_key")
    (machine / "broken").touch()
    logs = []

    def log(message: str) -> None:
        logs.append(message)
        (machine / "broken").unlink(missing_ok=True)
        if len(logs) == 2:
            raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        guard.pause(7, log, retry=0)
    assert "still billing" in logs[0]
    assert "asked for machine 7 to be paused" in logs[1]


def test_a_vast_instance_stops_itself(monkeypatch):
    calls = []

    class Api(http.server.BaseHTTPRequestHandler):
        def _reply(self):
            body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
            calls.append((self.command, self.path, self.headers["Authorization"], body))
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b'{"success": true}')

        do_GET = do_PUT = _reply  # noqa: N815

        def log_message(self, *args):
            pass

    with http.server.HTTPServer(("127.0.0.1", 0), Api) as server:
        threading.Thread(target=server.serve_forever, daemon=True).start()
        monkeypatch.setattr(guard, "VAST_API", f"http://127.0.0.1:{server.server_port}")
        monkeypatch.setenv("CONTAINER_ID", "42")
        monkeypatch.setenv("CONTAINER_API_KEY", "own")

        def stop(message: str) -> None:
            raise KeyboardInterrupt(message)

        assert guard.machine_id() == 42
        guard.check(42)
        with pytest.raises(KeyboardInterrupt, match="asked for machine 42"):
            guard.pause(42, stop)
        server.shutdown()
    assert calls == [
        ("GET", "/42/", "Bearer own", b""),
        ("PUT", "/42/", "Bearer own", b'{"state": "stopped"}'),
    ]


def _launch(machine: pathlib.Path, **env: str) -> subprocess.CompletedProcess:
    prime = machine / "prime-rl"
    prime.mkdir(exist_ok=True)
    uv = machine / "bin" / "uv"
    uv.write_text('#!/bin/sh\necho "$@" >"$HOME/launched"\nexec sleep 60\n')
    uv.chmod(0o755)
    settings = {"QUANT_RESEARCH_SECRET": "calibration", "OUT": str(machine / "out"), "RUN": "r"}
    return subprocess.run(
        ["bash", "scripts/selfhost/launch.sh", "--max-steps", "2"],
        cwd=SELFHOST.parents[1],
        env=os.environ | settings | {"PRIME_RL_DIR": str(prime)} | env,
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )


def test_launch_refuses_a_machine_it_could_not_pause(machine):
    (machine / "broken").touch()
    done = _launch(machine)
    assert done.returncode
    assert "cannot pause this machine" in done.stderr
    assert not (machine / "launched").exists()


def test_launch_replaces_the_guard_of_the_run_before(machine):
    pids, runs = [], []
    try:
        for _ in range(2):
            done = _launch(machine)
            assert not done.returncode, done.stderr
            runs.append(int(re.search(r"^pid (\d+);", done.stdout, re.MULTILINE)[1]))
            pids.append(int((machine / "out" / "guard.pid").read_text()))
            _wait_for(machine / "out" / "guard.log", f"watching pid {runs[-1]} on")
        # launch.sh signals the old guard and does not wait for it to exit.
        deadline = time.monotonic() + 20
        while guard._alive(pids[0]):
            assert time.monotonic() < deadline, "the first run's guard is still alive"
            time.sleep(0.05)
        assert guard._alive(pids[1])
        _wait_for(machine / "launched", "--max-steps 2")
    finally:
        for pid in pids + runs:
            if guard._alive(pid):
                os.kill(pid, 9)
