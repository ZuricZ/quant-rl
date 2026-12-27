# Like a fresh Vast.ai instance: root in a container, no Docker, no sudo.
set -e
grep CapEff /proc/self/status
command -v python3 git curl ps >/dev/null || { apt-get update -q && apt-get install -yq python3 git curl procps ca-certificates; } >/dev/null
curl -LsSf https://astral.sh/uv/install.sh | sh >/dev/null 2>&1; export PATH=$HOME/.local/bin:$PATH
cp -rL /src /repo; cd /repo
command -v docker >/dev/null || export PATH=/repo/scripts/selfhost/nodocker:$PATH
docker version | head -1
