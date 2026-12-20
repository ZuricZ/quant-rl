# Publishing

## Environments Hub

Bump `version` in `pyproject.toml`, then from the repository root:

```bash
prime env push
prime env push --name quant-research-notools
```

The second push lists the same package as `zuricz/quant-research-notools`,
because Hosted Training installs the Hub environment that a taskset id names.

## Task image

Prime builds the task image remotely from the Dockerfile, so push it again
after any change to the code the grader runs, and bump its tag:

```bash
prime images push quant-research:0.1.10 --context .
```
