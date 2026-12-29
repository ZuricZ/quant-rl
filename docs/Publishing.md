# Publishing

## Environments Hub

Bump `version` in `pyproject.toml`, then from the repository root:

```bash
prime env push
prime env push --name quant-research-notools
```

The second push lists the same package as `zuricz/quant-research-notools`,
because Hosted Training installs the Hub environment that a taskset id names.

Prime CLI 0.32.0 refuses the second push ("the package is 'quant-research'
in pyproject.toml, so it can't be pushed as 'quant-research-notools'"), so
that listing stays at 0.1.12 (9 December 2026) and lacks the realistic
market. Before a hosted no-tools run, push it with an older CLI that still
accepts `--name`: `uvx --from prime==<version> prime env push --name
quant-research-notools`.

## Task image

Prime builds the task image remotely from the Dockerfile, so push it again
after any change to the code the grader runs, and bump its tag:

```bash
prime images push quant-research:0.1.12 --context .
```
