. /src/.github/nodocker/setup.sh
time docker build -t quant-research:0.1.12 . >/tmp/build.log 2>&1 || { tail -30 /tmp/build.log; exit 1; }
tail -1 /tmp/build.log; du -sh /var/lib/nodocker
time docker run --detach --name warm --entrypoint sleep quant-research:0.1.12 infinity; docker rm -f warm
uv run --no-project -q --python 3.12 --with pytest --with pytest-xdist pytest -q -n 2 -rA -p no:cacheprovider --noconftest tests/test_nodocker.py tests/test_guard.py
