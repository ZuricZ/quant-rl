. /src/.github/nodocker/setup.sh
docker build -t quant-research:0.1.12 . >/tmp/build.log 2>&1 || { tail -30 /tmp/build.log; exit 1; }
command -v strace >/dev/null || apt-get install -yq strace >/dev/null 2>&1 || true
python3 .github/nodocker/bench.py
