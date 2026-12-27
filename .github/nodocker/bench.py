"""How long the grader takes inside a container, one at a time."""
import json, subprocess, sys, time
sys.path.insert(0, ".github/nodocker"); src = open(".github/nodocker/fake_model.py").read()
code = src.split("CODE = '''")[1].split("'''")[0]
sys.path.insert(0, "/repo")
subprocess.run(["docker", "run", "--detach", "--cpus", "2", "--name", "bench", "--entrypoint", "sleep", "quant-research:0.1.12", "infinity"], check=True)
request = {"seed": 1, "code": code, "claimed_sharpe": 0.1, "measurement": {}, "user": "nobody", "variation": None, "market": "economic", "idea": None}
subprocess.run(["docker", "exec", "-i", "bench", "sh", "-c", "cat > /tmp/r.json"], input=json.dumps(request).encode(), check=True)
start = time.time()
done = subprocess.run(["docker", "exec", "bench", "sh", "-c", "time python -m quant_research.grade /tmp/r.json /tmp/o.json; cat /tmp/o.json"], capture_output=True, text=True)
print(f"BENCH {time.time()-start:.1f}s", done.stdout[:500], done.stderr[-900:])
subprocess.run(["docker", "rm", "--force", "bench"])
