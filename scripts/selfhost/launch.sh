#!/usr/bin/env bash
# Launches the self-hosted RL run in the background on a VM set up by
# setup.sh. Run from this repository's root; see docs/Self-hosted RL.md.
#
# QUANT_RESEARCH_SECRET must be set (`calibration` pairs the evals with day
# 18). Extra arguments go to `uv run rl`: `--max-steps 2` for a first check,
# `--resume` to continue the run from its latest checkpoint.
set -euo pipefail

PRIME_RL_DIR=${PRIME_RL_DIR:-$HOME/prime-rl}
# uv as setup.sh installs it, for a shell started before that.
export PATH=$HOME/.local/bin:$PATH
CONFIG=$(pwd)/runs/prime-rl/selfhosted/lora-35b-economic.toml
OUT=${OUT:-$(pwd)/outputs/selfhosted-rl}
# A fixed name, so `--resume` finds the run directory again.
RUN=${RUN:-lora-35b-economic}

: "${QUANT_RESEARCH_SECRET:?set QUANT_RESEARCH_SECRET}"
test -f "$CONFIG" || { echo "run this from the quant-rl repository root" >&2; exit 1; }
mkdir -p "$OUT"
cd "$PRIME_RL_DIR"
nohup uv run rl @ "$CONFIG" --output-dir "$OUT" --run.name "$RUN" "$@" \
  >>"$OUT/$RUN.log" 2>&1 &
echo "pid $!; follow with: tail -f $OUT/$RUN.log"
