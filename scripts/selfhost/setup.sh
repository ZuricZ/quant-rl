#!/usr/bin/env bash
# One-time setup of a rented 2-GPU Linux VM for the self-hosted RL run:
# prime-rl at the commit Hosted Training used, this checkout's taskset in its
# environment, and the task image in local Docker. Run from this repository's
# root on the VM; see docs/Self-hosted RL.md.
#
# Needs: NVIDIA driver and Docker (JarvisLabs' VM template has both), git, and
# about 150 GB of disk: about 70 GB for the model, about 10 GB for prime-rl's
# environment, and checkpoints.
set -euo pipefail

PRIME_RL_COMMIT=ae84c92d64c4e56d08e7e2f25525583bda1df2ce
PRIME_RL_DIR=${PRIME_RL_DIR:-$HOME/prime-rl}
IMAGE=quant-research:0.1.12
REPO=$(pwd)

test -f "$REPO/runs/prime-rl/selfhosted/lora-35b-economic.toml" || {
  echo "run this from the quant-rl repository root" >&2
  exit 1
}
# Vast.ai's instances are containers: root, often without sudo, and no Docker.
if ! command -v sudo >/dev/null; then
  sudo() { "$@"; }
fi
if ! command -v docker >/dev/null; then
  export PATH=$REPO/scripts/selfhost/nodocker:$PATH
fi
nvidia-smi --query-gpu=name,memory.total --format=csv
docker info --format 'docker {{.ServerVersion}}'
echo "vCPUs: $(nproc)"

# Python.h and a compiler: prime-rl builds its CPU optimizer kernel at startup
# (the trainer fails without them), and Triton its driver.
sudo apt-get update -q
sudo apt-get install -y python3.12-dev g++

if ! command -v uv >/dev/null; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
  source "$HOME/.local/bin/env"
fi

# guard.py pauses the VM through this. Checked before the long part, so that
# the setup is not paid for on a machine that cannot be paused.
if [ "${GUARD:-on}" != off ]; then
  uv tool install -q jarvislabs==0.2.22  # Unused on Vast.ai.
  PATH=$HOME/.local/bin:$PATH python3 "$REPO/scripts/selfhost/guard.py" check
fi

if [ ! -d "$PRIME_RL_DIR" ]; then
  git clone https://github.com/PrimeIntellect-ai/prime-rl.git "$PRIME_RL_DIR"
fi
cd "$PRIME_RL_DIR"
git fetch -q origin
git checkout -q -f "$PRIME_RL_COMMIT"
# With offload = "full", this commit copies the LoRA adapter into the
# optimizer before initialising it, so the adapter stays near zero and
# nothing trains.
git apply "$REPO/scripts/selfhost/prime-rl-lora-init.patch"
# Lets a run start from a saved adapter: PRIME_RL_START_ADAPTER=<directory>.
git apply "$REPO/scripts/selfhost/prime-rl-start-adapter.patch"
# Over HTTPS: .gitmodules names SSH URLs, which need a GitHub key.
git config --global url."https://github.com/".insteadOf git@github.com:
git submodule update --init -- deps/verifiers deps/renderers deps/prime-envs deps/pydantic-config
uv sync --all-extras
# The taskset into prime-rl's environment, from this checkout. The
# environment's own verifiers (the submodule) must stay: the check below
# fails if this replaced it.
uv pip install --python .venv/bin/python -e "$REPO"
.venv/bin/python - <<'PY'
import importlib.metadata as md
import verifiers
import quant_research
print("verifiers", md.version("verifiers"), "from", verifiers.__file__)
print("quant-research", md.version("quant-research"))
assert "deps/verifiers" in verifiers.__file__, "the taskset install replaced prime-rl's verifiers"
PY
.venv/bin/python -c "import flash_attn"

cd "$REPO"
docker build -t "$IMAGE" .
# boot.sh skips the setup while this matches.
echo "$PRIME_RL_COMMIT" >"$PRIME_RL_DIR/.quant-rl-setup"
echo "Setup done. Launch with scripts/selfhost/launch.sh"
