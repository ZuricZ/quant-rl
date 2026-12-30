#!/usr/bin/env bash
# The report's eval: the untrained Qwen3.6-35B-A3B against one LoRA adapter, 60
# eval tasks, 2 rollouts each, on one 96 GB card set up by setup.sh. Run from
# this repository's root; see docs/Self-hosted RL.md.
#
# Usage: eval.sh <adapter directory> [adapter name, default step17]
#
# One vLLM server holds both. The eval runs as four halves of 60 rollouts,
# alternating the models, so a machine lost midway leaves a fair comparison.
# Rerunning the same command resumes: finished rollouts are kept, and only the
# missing or failed ones run.
#
# QUANT_RESEARCH_SECRET must be set (`calibration`, the public one). The VM
# pauses itself at the end, also after an error; GUARD=off leaves it running.
set -euo pipefail

ADAPTER=$(realpath "${1:?usage: eval.sh <adapter directory> [name]}")
NAME=${2:-step17}
MODEL=Qwen/Qwen3.6-35B-A3B
REPO=$(pwd)
PRIME_RL_DIR=${PRIME_RL_DIR:-$HOME/prime-rl}
CONFIGS=$REPO/runs/prime-rl/selfhosted
OUT=${OUT:-$REPO/outputs/selfhosted-eval}
# The router, and the engine behind it that loads adapters.
API=http://localhost:8000
ENGINE=http://localhost:8100
export PATH=$HOME/.local/bin:$PATH

: "${QUANT_RESEARCH_SECRET:?set QUANT_RESEARCH_SECRET}"
export QUANT_RESEARCH_SECRET
test -f "$CONFIGS/eval-35b-economic.toml" || {
  echo "run this from the quant-rl repository root" >&2
  exit 1
}
for f in adapter_config.json adapter_model.safetensors; do
  test -f "$ADAPTER/$f" || { echo "no $f in $ADAPTER" >&2; exit 1; }
done
mkdir -p "$OUT"
if [ "${GUARD:-on}" != off ]; then
  python3 "$REPO/scripts/selfhost/guard.py" check
fi

SERVER=
finish() {
  if [ -n "$SERVER" ]; then kill "$SERVER" 2>/dev/null || true; fi
  if [ "${GUARD:-on}" != off ]; then
    python3 "$REPO/scripts/selfhost/guard.py" pause
  fi
}
trap finish EXIT

cd "$PRIME_RL_DIR"
uv run inference @ "$CONFIGS/serve-35b-eval.toml" >>"$OUT/server.log" 2>&1 &
SERVER=$!
echo "waiting for vLLM: $OUT/server.log"
for _ in $(seq 180); do
  curl -sf "$ENGINE/health" >/dev/null && break
  kill -0 "$SERVER" || { echo "vLLM stopped: see $OUT/server.log" >&2; exit 1; }
  sleep 10
done

curl -sSf -X POST "$ENGINE/load_lora_adapter?weight_version=17" \
  -H 'content-type: application/json' \
  -d "{\"lora_name\": \"$NAME\", \"lora_path\": \"$ADAPTER\"}"
curl -sSf "$ENGINE/v1/models" | grep -q "\"$NAME\"" || {
  echo "vLLM does not list the adapter $NAME" >&2
  exit 1
}

for half in 1 2; do
  for model in "$MODEL-base" "$NAME"; do
    run=untrained-$half
    [ "$model" = "$NAME" ] && run=$NAME-$half
    # A run cut off before its first rollout has nothing to resume.
    how=--clean
    [ -d "$OUT/$run/monitors/file/traces" ] && how=--resume
    echo "$(date -u +%FT%TZ) $run $how"
    # 60 rollouts take about 20 minutes; a hung run must not bill all night.
    timeout 90m uv run eval @ "$CONFIGS/eval-35b-economic.toml" --model "$model" \
      --client.base-url "$API/v1" --output-dir "$OUT" --run.name "$run" \
      --no-dashboard "$how"
  done
done
echo "$(date -u +%FT%TZ) done: $OUT"
