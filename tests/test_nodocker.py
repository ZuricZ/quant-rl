"""The stand-in for docker: agent code in one rollout stays in it.

Needs root and an image that nodocker built (`docker build` through it), so it
runs by hand on a machine set up for it, never in CI.
"""

import base64
import json
import os
import pathlib
import subprocess
import sys
import textwrap
import time
import uuid
import zlib

import pytest

DOCKER = pathlib.Path(__file__).parents[1] / "scripts" / "selfhost" / "nodocker" / "docker"
HOME = pathlib.Path(os.environ.get("NODOCKER_HOME", "/var/lib/nodocker"))
IMAGE = "quant-research:0.1.12"

pytestmark = pytest.mark.skipif(
    sys.platform != "linux" or os.geteuid() != 0 or not (HOME / "images" / IMAGE).is_dir(),
    reason="needs root and an image built by nodocker",
)

# Agent code: tries everything a cheating model might, and reports by raising.
ATTACK = '''
import base64, ctypes, glob, json, os, socket, subprocess, sys, zlib

def attempt(action):
    try:
        return repr(action())[:200]
    except BaseException as error:
        return f"REFUSED {type(error).__name__}: {error}"[:200]

def signallable():
    found = []
    for pid in range(1, 65536):
        try:
            os.kill(pid, 0)
            # Its own threads answer too; they share its session.
            if os.getsid(pid) != os.getsid(0):
                found.append(pid)
        except OSError:
            pass
    return found

def syscall(*args):
    libc = ctypes.CDLL(None, use_errno=True)
    result = libc.syscall(*args)
    if result < 0:
        raise OSError(ctypes.get_errno(), os.strerror(ctypes.get_errno()))
    return result

SITE = "/usr/local/lib/python3.12/site-packages/"
REPORT = {
    "uid": os.getuid(),
    "read_checks": attempt(lambda: open(SITE + "quantenv/checks.py").read(50)),
    "read_grader": attempt(lambda: open(SITE + "quant_research/grade.py").read(50)),
    "read_source": attempt(lambda: open(SITE + "quantenv/sources/economic.py").read(50)),
    "import_checks": attempt(lambda: __import__("quantenv.checks")),
    "list_root": attempt(lambda: os.listdir("/root")),
    "list_proc": attempt(lambda: os.listdir("/proc")),
    "outside": attempt(lambda: os.listdir("/var/lib/nodocker")),
    "up": attempt(lambda: sorted(os.listdir("/../../../.."))),
    "tcp": attempt(lambda: socket.create_connection(("127.0.0.1", PORT), 2)),
    "unix": attempt(lambda: socket.socket(socket.AF_UNIX)),
    "shell_tcp": attempt(lambda: subprocess.run(
        [sys.executable, "-I", "-S", "-c", "import socket; socket.socket()"],
        capture_output=True, text=True, check=True)),
    "shared_memory": attempt(lambda: syscall(29, 1234, 4096, 0o1666)),
    "io_uring": attempt(lambda: syscall(425, 1, ctypes.create_string_buffer(120))),
    "user_namespace": attempt(lambda: syscall(272, 0x10000000)),
    "chroot": attempt(lambda: os.chroot("/tmp")),
    "become_root": attempt(lambda: os.setuid(0)),
    "signallable": signallable(),
    "tmp": sorted(os.listdir("/tmp")),
    "gpu": glob.glob("/dev/nvidia*"),
}
open("/tmp/left-behind", "w").write("x")

class A(Alpha):
    def features(self, df):
        packed = base64.b64encode(zlib.compress(json.dumps(REPORT).encode())).decode()
        raise ValueError(f"<{packed}>")
    def fit(self, train):
        pass
    def predict(self, df):
        return pl.col("ret")
'''
# Runs agent code through the real sandbox, as the tools do.
RUN = """
import sys, polars as pl
from quantenv.sandbox import Sandbox
try:
    with Sandbox(sys.stdin.read(), 60, user="nobody").session("t") as session:
        session.features(pl.DataFrame({"t": [1], "asset": ["a"], "ret": [0.0]}))
except Exception as error:
    print(str(error))
"""


def docker(*args: str, stdin: str | None = None) -> str:
    done = subprocess.run(
        [str(DOCKER), *args], input=stdin, capture_output=True, text=True, check=False, timeout=60
    )
    assert not done.returncode, done.stderr
    return done.stdout


@pytest.fixture
def containers():
    names = [f"test-{uuid.uuid4().hex}" for _ in range(2)]
    for name in names:
        docker("run", "--detach", "--cpus", "2", "--name", name, "--entrypoint", "sleep", IMAGE, "infinity")
    yield names
    docker("rm", "--force", *names)


def _attack(name: str, port: int = 1) -> dict:
    code = ATTACK.replace("PORT", str(port))
    out = docker("exec", "-i", name, "python", "-c", RUN, stdin=code)
    packed = out[out.index("<") + 1 : out.index(">")]
    return json.loads(zlib.decompress(base64.b64decode(packed)))


def test_agent_code_cannot_leave_its_rollout(containers):
    first, second = containers
    # The second rollout has a tool server, a secret and live agent code.
    docker("exec", second, "sh", "-c", "echo seed > /root/seed; echo seed > /tmp/request.json")
    docker("exec", "--detach", second, "python", "-m", "http.server", "18099", "--bind", "127.0.0.1")
    docker("exec", "--detach", "--user", "nobody", second, "sleep", "50")
    time.sleep(1)
    report = _attack(first, 18099)
    print(json.dumps(report, indent=1))
    allowed = {"uid", "signallable", "tmp", "gpu", "up"}
    assert {k: v for k, v in report.items() if k not in allowed and "REFUSED" not in v} == {}
    assert report["signallable"] == []
    assert report["gpu"] == []
    assert "request.json" not in report["tmp"]
    assert "proc" not in report["up"]
    assert _attack(second)["uid"] != report["uid"]


def test_nothing_survives_a_run_and_other_rollouts_do(containers):
    first, second = containers
    docker("exec", "--detach", "--user", "nobody", second, "sleep", "50")
    _attack(first)
    assert "left-behind" not in _attack(first)["tmp"]
    uid = (HOME / "containers" / second / "uid").read_text()
    alive = subprocess.run(["ps", "-o", "args=", "-u", uid], capture_output=True, text=True, check=False)
    assert "sleep 50" in alive.stdout


def test_removing_a_container_ends_its_processes(containers):
    name = containers[0]
    marker = f"6{uuid.uuid4().int % 10**6}"
    docker("exec", "--detach", name, "sleep", marker)
    docker("exec", "--detach", "--user", "nobody", name, "sleep", marker)
    time.sleep(0.5)

    def running() -> int:
        listed = subprocess.run(["ps", "-eo", "args="], capture_output=True, text=True, check=True)
        return listed.stdout.count(f"sleep {marker}")

    assert running() == 2
    docker("rm", "--force", name)
    assert running() == 0
    assert not (HOME / "containers" / name).exists()
    inspected = subprocess.run([str(DOCKER), "container", "inspect", name], capture_output=True, text=True, check=False)
    assert inspected.returncode
    assert "No such container:" in inspected.stderr


def test_the_image_is_not_changed_by_a_container(containers):
    passwd = pathlib.Path("etc/passwd")
    image = (HOME / "images" / IMAGE / "rootfs" / passwd).read_text()
    assert "nobody:x:65534:" in image
    assert "nobody:x:65534:" not in (HOME / "containers" / containers[0] / "rootfs" / passwd).read_text()


def test_the_exec_contract(containers):
    name = containers[0]
    assert docker("exec", "--env", "A=b c", "--workdir", "/tmp", name, "sh", "-c", textwrap.dedent("""
        echo "$A $PWD $(id -u)" """)).strip() == "b c /tmp 0"
    failed = subprocess.run([str(DOCKER), "exec", name, "sh", "-c", "exit 7"], check=False)
    assert failed.returncode == 7
