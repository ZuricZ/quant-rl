#!/usr/bin/env bash
# Launches the self-hosted RL run in the background on a VM set up by
# setup.sh. Run from this repository's root; see docs/Self-hosted RL.md.
#
# QUANT_RESEARCH_SECRET must be set (`calibration` pairs the evals with day
# 18). Extra arguments go to `uv run rl`: `--max-steps 2` for a first check,
# `--resume` to continue the run from its latest checkpoint.
#
# guard.py then watches the run and pauses the VM when it is over, so this
# refuses to launch if the VM could not be paused. GUARD=off launches without
# it, for a machine that is not JarvisLabs'.
set -euo pipefail

PRIME_RL_DIR=${PRIME_RL_DIR:-$HOME/prime-rl}
# uv as setup.sh installs it, for a shell started before that.
export PATH=$HOME/.local/bin:$PATH
# Without Docker, as on Vast.ai, rollouts run in chroots.
if ! command -v docker >/dev/null; then
  export PATH=$(pwd)/scripts/selfhost/nodocker:$PATH
fi
GUARD_PY=$(pwd)/scripts/selfhost/guard.py
CONFIG=$(pwd)/runs/prime-rl/selfhosted/lora-35b-economic.toml
OUT=${OUT:-$(pwd)/outputs/selfhosted-rl}
# A fixed name, so `--resume` finds the run directory again.
RUN=${RUN:-lora-35b-economic}

: "${QUANT_RESEARCH_SECRET:?set QUANT_RESEARCH_SECRET}"
test -f "$CONFIG" || { echo "run this from the quant-rl repository root" >&2; exit 1; }
mkdir -p "$OUT"
if [ "${GUARD:-on}" != off ]; then
  python3 "$GUARD_PY" check
  # The last run's guard would pause the VM under this run.
  OLD=$(cat "$OUT/guard.pid" 2>/dev/null || true)
  if [ -n "$OLD" ] && grep -qs guard.py "/proc/$OLD/cmdline"; then
    kill "$OLD"
  fi
fi
cd "$PRIME_RL_DIR"
nohup uv run rl @ "$CONFIG" --output-dir "$OUT" --run.name "$RUN" "$@" \
  >>"$OUT/$RUN.log" 2>&1 &
PID=$!
echo "pid $PID; follow with: tail -f $OUT/$RUN.log"
if [ "${GUARD:-on}" != off ]; then
  nohup python3 "$GUARD_PY" watch --pid "$PID" --run-dir "$OUT/$RUN" \
    >>"$OUT/guard.log" 2>&1 &
  echo $! >"$OUT/guard.pid"
  echo "the VM pauses itself when the run is over: $OUT/guard.log"
fi
