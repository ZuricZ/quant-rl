"""Times one grading run in a container, with parts of nodocker changed."""
import json, os, pathlib, resource, shutil, subprocess, sys, time
IMAGE = "quant-research:0.1.12"
code = open(".github/nodocker/fake_model.py").read().split("CODE = '''")[1].split("'''")[0]
request = {"seed": 1, "code": code, "claimed_sharpe": 0.1, "measurement": {}, "user": "nobody", "variation": None, "market": "economic", "idea": None}
real = "nodocker" not in subprocess.run(["docker", "version"], capture_output=True, text=True).stdout
def bench(label, cpus="2", change=None, wrap=()):
    name = "bench" + str(time.time_ns())
    subprocess.run(["docker", "run", "--detach", *(["--cpus", cpus] if cpus else []), "--name", name, "--entrypoint", "sleep", IMAGE, "infinity"], check=True, capture_output=True)
    subprocess.run(["docker", "exec", "-i", name, "sh", "-c", "cat > /tmp/r.json"], input=json.dumps(request).encode(), check=True)
    if change: change(pathlib.Path("/var/lib/nodocker/containers") / name / "rootfs")
    a, t = resource.getrusage(resource.RUSAGE_CHILDREN), time.time()
    done = subprocess.run([*wrap, "docker", "exec", name, "python", "-m", "quant_research.grade", "/tmp/r.json", "/tmp/o.json"], capture_output=True, text=True)
    t, b = time.time() - t, resource.getrusage(resource.RUSAGE_CHILDREN)
    out = subprocess.run(["docker", "exec", name, "cat", "/tmp/o.json"], capture_output=True, text=True).stdout
    error = json.loads(out)["error"] if out else done.stderr[-600:]
    print(f"BENCH {label}: {t:.1f}s wall, user {b.ru_utime-a.ru_utime:.0f}s sys {b.ru_stime-a.ru_stime:.0f}s error={error!r}", flush=True)
    subprocess.run(["docker", "rm", "--force", name], capture_output=True)
    return done.stderr
def no_filter(root): next(root.glob("usr/local/lib/python3.*/site-packages/sitecustomize.py")).unlink()
def no_pyc(root): pass
def fake_sys(root):
    for f in ("sys/fs/cgroup/cpu.max", "proc/self/cgroup", "proc/cpuinfo", "proc/meminfo", "proc/self/status", "proc/stat", "proc/self/maps", "sys/devices/system/cpu/online", "sys/devices/system/cpu/possible"):
        try: data = open("/" + f).read()
        except OSError: continue
        (root / f).parent.mkdir(parents=True, exist_ok=True); (root / f).write_text(data)
print("cpus", os.cpu_count(), "real docker", real)
bench("as it is"); bench("as it is, again")
if not real:
    bench("no cpu pinning", cpus=None)
    bench("no seccomp filter", change=no_filter)
    bench("copied /proc and /sys files", change=fake_sys)
    err = bench("strace", wrap=("strace", "-f", "-c", "-S", "time", "-U", "time,calls,errors,name", "-o", "/tmp/st"))
    print("\n".join(open("/tmp/st").read().splitlines()[:16]))
    bench("strace files", wrap=("strace", "-f", "-e", "trace=openat,open,readlink", "-o", "/tmp/sf"))
    import collections, re
    c = collections.Counter(re.findall(r'"(/(?:proc|sys)[^"]*)".*= -1', open("/tmp/sf").read())); print("MISSING", c.most_common(25))
