# 35B run: data and decision notes

Source notes for the training report. Steps are numbered 1-17 over the whole
run.

## Data

- `steps.csv`: one row per training step, from the trained batches. `reward` is
  before the length penalty, `shaped_reward` after it. `future_data` and
  `invalid` are shares of rollouts.
- `rollouts.csv`: one row per finished rollout, 1,109 train and 105 eval. It has
  more train rollouts than `steps.csv` counts, because some were never trained
  on, so per-step means differ slightly. `step` is the step the rollout was
  started for.
- `traces/evals-20-analyses-40-turns.jsonl.gz`: the evals of step 6 (45 of 60
  tasks finished) and step 17 (60 of 60), at the taskset's default budgets.
- `eval.csv`: one row per rollout of the final eval (1 January 2027), untrained
  against step 17, with the columns of `rollouts.csv`. `invalid` is also 1 for
  a rollout that never submitted.
- `traces/eval-<run>.jsonl.gz`: the full rollouts of its four runs, 60 each.
- `logs/`: the logs of those runs, and of `eval.sh` in `eval.log.gz`, without
  terminal colours, home paths and the machine id.

The raw logs and the adapters (steps 6 and 14-17) are on the owner's PC only.

## Decisions

1. **bf16 model, fp32 masters for LoRA** (23 December, 65ce93b). Loading in fp32
   needed about 140 GB and ran out of memory. bf16 takes about 70 GB, and the
   optimizer keeps fp32 copies of the adapter in CPU memory, so small updates
   are not rounded away.
2. **Adapter initialised before the optimizer** (24 December, 67ecba0). The first
   self-hosted run trained nothing: the optimizer copied the adapter before it
   was initialised and wrote the near-zero copy back. Known upstream as
   prime-rl issue 4740 and PR 4746. After it, a guard checks that the first
   trained adapter has changed (8fab78f).
3. **Learning rate 5e-5, rank 8, alpha 32**: the settings of the 9B runs, kept
   for all 17 steps.
4. **Length penalty 3.4e-6 per token of cost** (20 December, ec1f892). It aims at
   a median cost of 10,000 (output plus a quarter of input tokens) while
   staying below the spread of honest rewards. Reasoning in
   `runs/prime-rl/lora-35b-economic.toml`.
5. **40,000 tokens of context, 8 analyses, 25 turns in training** (22 and 23
   December, e277401, ef8590a), for trainer memory and sandbox time. The evals
   kept 20 analyses and 40 turns; see 9.
6. **`check` reports future data, and the prompt shows the `.over` order** (28
   December, 57ad351). Reward fell over steps 1-6. 17% of rollouts used future
   data and scored 0, and in 48 of those 72 cases `check` had just said "ok".
   On old submissions the new `check` caught 66 of 72 bad ones and wrongly
   flagged 1 of 60 clean ones. Share of future data in trained batches: 18%
   over steps 1-6, 2% over steps 7-17.
7. **48 rollouts a step instead of 32** (from step 7), 6 tasks a step instead of
   4, for less noisy updates. The optimizer started fresh, from the step 6
   adapter (d3b6e15).
8. **Speculative decoding** with the model's own draft head, 1 token ahead (from
   step 7). 88% of guesses were accepted in an early reading; about 910
   tokens/s against 720-760 before, on different hardware.
9. **The eval gets the training budgets** (29 December, 0bfc6ae). At step 17, 16
   of 60 eval rollouts never submitted, against 38 of 688 (6%) in training. 14
   had filled the context and 2 hit the 16,384-token limit of one turn. They
   had 20 analyses and used 11.9 on average, against 7.5 in training, with the
   same context. The prompt never mentions the context limit.
10. **The task image pins `renderers`** (1 January 2027). The image's indirect
   dependencies were unpinned, `renderers` 0.5.0 came out the day before, and
   verifiers 0.5.2 could not import it, so every rollout of the eval's first try
   failed at startup. The eval ran on an image with `renderers` 0.4.1, the
   version in `uv.lock`; nothing of the failed try is counted.

## Findings not acted on

- Of 650 training submissions in steps 7-17, code that had not been tested in
  that exact form was invalid in 37 of 402 cases, tested code in 1 of 248.
  `submit` stays final and `check` is for checking (owner's decision).
- Earlier evals, on the same 45 tasks: 0.39 at step 6, 0.53 at step 17, +0.14
  +- 0.08; averaged over the 30 markets +0.11 +- 0.08. Never submitted: 20
  against 13. On the 16 tasks clean in both, +0.02 +- 0.03. There is no eval of
  the untrained model in this setup.
