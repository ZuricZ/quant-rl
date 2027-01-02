"""Pauses a rented machine once paying for it stops being useful.

`launch.sh` starts this beside the RL run. It pauses the machine when the run
ends or crashes, when it makes no progress for a long time, or when the first
trained adapter shows that the run is not learning. It works on JarvisLabs,
through the `jl` command, and on Vast.ai, whose instances come with their own
id and API key. It needs only the standard library otherwise, so it works
without prime-rl's environment.

    python3 guard.py check                       # can this machine be paused?
    python3 guard.py pause                       # pause it now
    python3 guard.py watch --pid PID --run-dir DIR
"""

import argparse
import dataclasses
import json
import math
import os
import pathlib
import re
import socket
import statistics
import struct
import subprocess
import time
import urllib.request
from collections.abc import Callable

VAST_API = "https://console.vast.ai/api/v0/instances"
KEY_FILE = pathlib.Path.home() / ".jl_key"
# Values read from each tensor: enough for its size to within about 10%.
SAMPLE = 64
# A fresh lora_A measures 1.0 against its initialisation, and a whole run at
# lr 5e-5 barely moves it. The run that trained nothing measured 0.002-0.013.
MIN_A_RATIO = 0.1
# Experts that no token reached keep a zero lora_B, so not all of them move.
MIN_B_MOVED = 0.1


@dataclasses.dataclass(frozen=True)
class AdapterHealth:
    """How far an adapter is from one that trains.

    Attributes:
        a_ratio: Median size of the lora_A tensors, relative to a fresh one.
        b_moved: Share of the lora_B tensors that are no longer zero.
    """

    a_ratio: float
    b_moved: float

    @property
    def trains(self) -> bool:
        """Whether the adapter was initialised and is being updated."""
        # Written so that NaN fails.
        return self.a_ratio >= MIN_A_RATIO and self.b_moved >= MIN_B_MOVED


def _floats(raw: bytes, dtype: str) -> list[float]:
    """Decodes little-endian BF16 or F32 values."""
    if dtype == "BF16":
        # bfloat16 is the upper half of a float32.
        raw = b"".join(b"\0\0" + raw[i : i + 2] for i in range(0, len(raw), 2))
    elif dtype != "F32":
        raise ValueError(f"unsupported adapter dtype {dtype}")
    return list(struct.unpack(f"<{len(raw) // 4}f", raw))


def adapter_health(path: pathlib.Path) -> AdapterHealth:
    """Measures an adapter from a sample of every tensor.

    Args:
        path: A PEFT `adapter_model.safetensors`.

    Returns:
        The adapter's health.

    Raises:
        ValueError: If the file holds no LoRA tensors, or an unknown dtype.
    """
    ratios, moved = [], []
    with path.open("rb") as file:
        (size,) = struct.unpack("<Q", file.read(8))
        header = json.loads(file.read(size))
        for name, tensor in header.items():
            if ".lora_A." not in name and ".lora_B." not in name:
                continue
            start, end = tensor["data_offsets"]
            width = 2 if tensor["dtype"] == "BF16" else 4
            file.seek(8 + size + start)
            values = _floats(file.read(min(end - start, SAMPLE * width)), tensor["dtype"])
            if ".lora_A." in name:
                rms = math.sqrt(statistics.fmean(v * v for v in values))
                # kaiming_uniform_(a=sqrt(5)) has this standard deviation.
                ratios.append(rms * math.sqrt(3 * tensor["shape"][-1]))
            else:
                moved.append(any(values))
    if not ratios or not moved:
        raise ValueError(f"no LoRA tensors in {path}")
    return AdapterHealth(statistics.median(ratios), statistics.fmean(moved))


def newest_broadcast(run_dir: pathlib.Path, since: float) -> tuple[int, pathlib.Path] | None:
    """Finds the newest complete adapter that this launch published.

    Args:
        run_dir: The run's directory.
        since: Ignore adapters finished before this time, in seconds since
            the epoch: an earlier launch under the same name left them.

    Returns:
        The adapter's step and file, or None.
    """
    found = []
    for marker in run_dir.glob("broadcasts/step_*/.finished"):
        try:
            if marker.stat().st_mtime >= since:
                step = int(marker.parent.name.removeprefix("step_"))
                found.append((step, marker.parent / "adapter_model.safetensors"))
        except FileNotFoundError:
            continue  # prime-rl deleted it meanwhile.
    return max(found, default=None)


def _alive(pid: int) -> bool:
    """Whether a process exists and is not a zombie."""
    try:
        stat = pathlib.Path(f"/proc/{pid}/stat").read_text()
    except (FileNotFoundError, ProcessLookupError):
        return False
    return stat.rpartition(")")[2].split()[0] != "Z"


def watch(
    pid: int,
    run_dir: pathlib.Path,
    *,
    since: float,
    grace: float,
    stall: float,
    poll: float,
    log: Callable[[str], None],
) -> str:
    """Waits until the machine should be paused.

    Args:
        pid: The run's process.
        run_dir: The run's directory.
        since: When the run was launched, in seconds since the epoch.
        grace: Seconds to wait after the run's process ends, to copy files or
            launch again.
        stall: Seconds without a new training step that count as a hang.
        poll: Seconds between checks.
        log: Receives progress messages.

    Returns:
        Why the machine should be paused.
    """
    checked = False
    last_step, last_progress = -1, time.monotonic()
    while True:
        if not _alive(pid):
            log(f"the run's process ended; pausing in {grace:.0f} s")
            time.sleep(grace)
            return "the run ended"
        newest = newest_broadcast(run_dir, since)
        if newest and newest[0] > last_step:
            last_step, last_progress = newest[0], time.monotonic()
        # Step 0 is published before any training, and looks healthy even when
        # the first update then destroys the adapter.
        if newest and newest[0] >= 1 and not checked:
            try:
                health = adapter_health(newest[1])
            except FileNotFoundError:
                continue  # prime-rl deleted it meanwhile; a newer one exists.
            except (ValueError, KeyError, struct.error) as error:
                return f"not learning: cannot check the adapter: {error}"
            log(f"adapter at step {newest[0]}: {health}")
            if not health.trains:
                return f"not learning: {health}"
            checked = True
        if time.monotonic() - last_progress > stall:
            return f"no new training step for {stall / 60:.0f} minutes"
        time.sleep(poll)


def _vast_instance() -> tuple[int, str] | None:
    """This Vast.ai instance's id and API key, or None on other machines."""
    env = dict(os.environ)
    if "CONTAINER_API_KEY" not in env:
        # An SSH session does not inherit them from the container.
        try:
            first = pathlib.Path("/proc/1/environ").read_bytes().decode(errors="replace")
        except OSError:
            return None
        env = dict(entry.split("=", 1) for entry in first.split("\0") if "=" in entry)
    if "CONTAINER_API_KEY" not in env or "CONTAINER_ID" not in env:
        return None
    return int(env["CONTAINER_ID"]), env["CONTAINER_API_KEY"]


def _vast(key: str, machine: int, body: dict | None = None) -> dict:
    """Reads a Vast.ai instance, or changes it with `body`.

    Raises:
        RuntimeError: If the request fails.
    """
    request = urllib.request.Request(
        f"{VAST_API}/{machine}/",
        data=None if body is None else json.dumps(body).encode(),
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
        method="GET" if body is None else "PUT",
    )
    try:
        with urllib.request.urlopen(request, timeout=60) as reply:
            return json.load(reply)
    except (OSError, ValueError) as error:
        raise RuntimeError(f"Vast.ai refused: {error}") from error


def machine_id() -> int:
    """Returns this machine's id at its provider.

    On JarvisLabs that is $JL_MACHINE_ID, or taken from the hostname.

    Raises:
        RuntimeError: If neither names one.
    """
    if vast := _vast_instance():
        return vast[0]
    if value := os.environ.get("JL_MACHINE_ID"):
        return int(value)
    match = re.fullmatch(r"jl-vm-(\d+)", socket.gethostname())
    if match is None:
        raise RuntimeError(f"no JarvisLabs id in hostname {socket.gethostname()}; set JL_MACHINE_ID")
    return int(match[1])


def _jl(*args: str) -> dict:
    """Runs a `jl` command and returns its JSON output.

    Raises:
        RuntimeError: If there is no key or the command fails.
    """
    if not KEY_FILE.is_file():
        raise RuntimeError(f"no JarvisLabs API key in {KEY_FILE}")
    env = os.environ | {"JL_API_KEY": KEY_FILE.read_text().strip()}
    try:
        done = subprocess.run(
            ["jl", *args, "--json"], env=env, capture_output=True, text=True, timeout=120, check=False
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        raise RuntimeError(f"jl {args[0]} failed: {error}") from error
    if done.returncode:
        raise RuntimeError(f"jl {args[0]} failed: {(done.stdout + done.stderr).strip()[-300:]}")
    try:
        return json.loads(done.stdout)
    except ValueError as error:
        raise RuntimeError(f"jl {args[0]} printed no JSON") from error


def check(machine: int) -> None:
    """Checks that the key works and the id is a running machine's.

    Raises:
        RuntimeError: If the machine could not be paused later.
    """
    if vast := _vast_instance():
        _vast(vast[1], machine)
        return
    status = _jl("get", str(machine)).get("status")
    if status != "Running":
        raise RuntimeError(f"machine {machine} is {status}, not Running: is that this machine?")


def pause(machine: int, log: Callable[[str], None], retry: float = 60) -> None:
    """Pauses the machine, trying again until it goes down.

    Args:
        machine: Its id at the provider.
        log: Receives progress messages.
        retry: Seconds between attempts.
    """
    while True:
        try:
            if vast := _vast_instance():
                reply = _vast(vast[1], machine, {"state": "stopped"})
                if not reply.get("success"):
                    raise RuntimeError(f"Vast.ai refused: {reply}")
            else:
                _jl("pause", str(machine), "--yes")
            log(f"asked for machine {machine} to be paused")
        except RuntimeError as error:
            log(f"PAUSE FAILED, still billing: {error}")
        time.sleep(retry)


def _log(message: str) -> None:
    print(time.strftime("%FT%TZ", time.gmtime()), message, flush=True)


def main() -> None:
    """Runs the command line."""
    parser = argparse.ArgumentParser(description="Pause this machine when its run is over.")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("check", help="check that this machine can be paused")
    commands.add_parser("pause", help="pause this machine now")
    watcher = commands.add_parser("watch", help="pause this machine when a run is over")
    watcher.add_argument("--pid", type=int, required=True)
    watcher.add_argument("--run-dir", type=pathlib.Path, required=True)
    watcher.add_argument("--grace", type=float, default=300, help="seconds after the run ends")
    # The slowest step so far took 15 minutes, and an eval 23.
    watcher.add_argument("--stall", type=float, default=5400, help="seconds without a new step")
    watcher.add_argument("--poll", type=float, default=30, help="seconds between checks")
    args = parser.parse_args()

    since = time.time()
    machine = machine_id()
    if args.command == "check":
        try:
            check(machine)
        except RuntimeError as error:
            raise SystemExit(f"cannot pause this machine: {error}") from error
        print(f"machine {machine} is running and can be paused with this key")
        return
    if args.command == "watch":
        _log(f"watching pid {args.pid} on machine {machine}")
        try:
            reason = watch(
                args.pid,
                args.run_dir,
                since=since,
                grace=args.grace,
                stall=args.stall,
                poll=args.poll,
                log=_log,
            )
        except Exception as error:  # Unwatched, the machine would bill forever.
            reason = f"the guard failed: {error!r}"
        if reason.startswith("not learning"):
            # boot.sh would otherwise resume it when the machine restarts.
            args.run_dir.with_name(args.run_dir.name + ".autoresume").unlink(missing_ok=True)
        _log(f"pausing: {reason}")
    pause(machine, _log)


if __name__ == "__main__":
    main()
