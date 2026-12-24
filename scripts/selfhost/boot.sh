#!/usr/bin/env bash
# For a VM's startup script, on a spot machine that can be cut off: on each
# boot, sets the machine up if that never finished and resumes the run from its
# latest checkpoint. It resumes only a run that you have opted in with
# `touch outputs/selfhosted-rl/<run name>.autoresume`, that has a checkpoint,
# and that has not reached its last step. Logs to
# outputs/selfhosted-rl/boot.log.
#
# Usage: boot.sh <path of the quant-rl checkout> [run name]
set -euo pipefail

REPO=${1:?usage: boot.sh <quant-rl checkout> [run name]}
RUN=${2:-lora-35b-economic-full}
LAST_STEP=30
OUT=$REPO/outputs/selfhosted-rl
mkdir -p "$OUT"
exec >>"$OUT/boot.log" 2>&1
echo "boot $(date -u +%FT%TZ)"

# Docker and the GPUs can come up after the startup script starts.
for _ in $(seq 60); do
  docker info >/dev/null 2>&1 && nvidia-smi >/dev/null 2>&1 && break
  sleep 5
done

cd "$REPO"
# The disk keeps the setup: redo it only if it never finished.
MARK=${PRIME_RL_DIR:-$HOME/prime-rl}/.quant-rl-setup
if [ -f "$MARK" ]; then
  echo "setup already done"
else
  scripts/selfhost/setup.sh
fi

CKPT=$OUT/$RUN/checkpoints
if [ ! -f "$OUT/$RUN.autoresume" ]; then
  echo "not resuming: no $OUT/$RUN.autoresume"
elif ! ls -d "$CKPT"/step_* >/dev/null 2>&1; then
  echo "not resuming: no checkpoint in $CKPT"
elif [ -d "$CKPT/step_$LAST_STEP" ]; then
  echo "not resuming: step $LAST_STEP is saved, the run is done"
else
  export QUANT_RESEARCH_SECRET=${QUANT_RESEARCH_SECRET:-calibration}
  RUN=$RUN scripts/selfhost/launch.sh --resume
fi
