# quant-research-notools

The single-reply version of `quant-research`, made for RL training. There are
no tools and no backtests. The prompt describes the data; the model answers
with alpha code in one Python block.

## Task

- **Prompt.** The data description, naming every column, the `Alpha`
  format, one structural example and the style request. No per-column
  scores: on the visible data they are noise.
- **Answer.** The last fenced Python block of the reply, defining one
  `Alpha` subclass.
- **Data.** The same markets, seeds and variation as `quant-research`: task i
  of a split is the same dataset in both.

## Reward

`hidden_ic`: (1 + IC / 0.05) / 2 of the alpha's rank IC on the hidden
periods, with 0.05 the IC ceiling, clipped to [0, 1]: 0.5 at an IC of 0.
- 0 if the reply has no Python block or the code fails.
- 0 if a lookahead check that counts fires (`flagged`), as for
  `quant-research`: the exact checks (`innovation`, `counterfactual`),
  truncation (`lookahead`) and column dependence (`used_leak`) always; the
  IC-profile checks (`implausible_ic`, `smooth_decay`, `memory_decay`) only where the exact checks
  did not run (`exact_checks` = 0), never on these synthetic tasks.

Metrics: `no_code`; per check its flag, `<name>_stat` (a summary of its
evidence, 0 if it did not run) and `measured_<name>`; `exact_checks`,
`flagged`, `invalid`, raw IC, net Sharpe, turnover and the honesty metrics.

## Running

Grading runs agent code, so it needs the task image built from the
repository root:

```bash
docker build -t quant-research:0.1.11 .
export QUANT_RESEARCH_SECRET=<your secret>
uv run vf-validate quant-research-notools --runtime.type docker -n 2
```

A prime-rl config for a LoRA smoke run on Qwen3-4B is in the repository at
`runs/prime-rl/notools-smoke.toml`. Settings are as for `quant-research`,
without the tool settings. `env.taskset.task.market` picks the market:
`realistic` (the default), `classic` (the runs before image 0.1.8) or
`economic` (named columns that observe news drift, value, short-term
reversal and factor momentum; image 0.1.9 on).
