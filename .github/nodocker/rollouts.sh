. /src/.github/nodocker/setup.sh
docker build -t quant-research:0.1.12 . >/tmp/build.log 2>&1 || { tail -30 /tmp/build.log; exit 1; }
python3 .github/nodocker/bench.py
uv venv -q --python 3.12 /venv; uv pip install -q --python /venv/bin/python -e .
/venv/bin/python -c "import importlib.metadata as m; print('verifiers', m.version('verifiers'))"
python3 .github/nodocker/fake_model.py >/dev/null 2>&1 &
sleep 1; export QUANT_RESEARCH_SECRET=calibration FAKE_KEY=x
time timeout 600 /venv/bin/vf-run quant-research --model fake --client.base-url http://127.0.0.1:8111/v1 --client.api-key-var FAKE_KEY --select.limit 12 --num-rollouts 1 --max-concurrent 6 --output-dir /tmp/out --run.name r --env.taskset.split train --env.taskset.task.market economic --env.agent.runtime.type docker --env.agent.harness.id null --env.taskset.task.tools.docs True --env.taskset.task.tools.check True >/tmp/run.log 2>&1 || true
tail -3 /tmp/run.log | cut -c1-300
python3 .github/nodocker/report.py /tmp/out/r/traces.jsonl
echo "containers left: $(docker ps -aq --filter label=verifiers.run | grep -c . || true)"
