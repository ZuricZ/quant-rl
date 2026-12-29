# 35B training report: design

## Intent

Show potential interviewers and interested technical readers that this project
ends in a working RL run: a 35B mixture-of-experts model, trained with GRPO and
LoRA on a custom, hard-to-game environment for little money. A skimmer should
get the headline from the README in 30 seconds; a technical reader should be
able to check every number.

## Approaches

1. **Chosen: `docs/Training report.md`, plus a short README summary.** Serves
   both readers.
2. Extend `docs/Write-up.md`. One document, but it covers the eval, and the
   training story would be buried.
3. A web page with interactive plots. Looks best, but costs more and sits apart
   from the code.

## What the report claims

- **Headline:** the eval score of step 17 against the untrained model, whatever
  it turns out to be. Written after the eval below.
- **Two stages, one step axis.** Steps 1-6 used 32 rollouts a step (40 at
  step 5), steps 7-17 used 48. At step 7 the optimizer started fresh, and
  `check` and the prompt changed. Plots run from 1 to 17 with a thin labelled
  line at step 7, and the methods say so in one sentence. The report never
  calls the run uninterrupted. Machine losses and restarts are left out of the
  story: one line says that it ran on spot machines and resumed from saves.
- **The jump at step 7 is credited to the environment change, not to RL.**
  Mean training reward was 0.46 over steps 1-6 and 0.60 over steps 7-17, and
  rollouts using future data fell from about 18% to 2%, at the step where
  `check` began to warn about it. Within each stage the reward does not rise,
  and each step has new tasks, so the training curve alone is not evidence of
  learning. The eval is.
- **Room to improve:** 17 small steps, one run, one seed. More budget is the
  next experiment, not a promised gain.

## The eval

- Untrained Qwen3.6-35B-A3B and step 17, both with today's `check` and prompt,
  so the comparison isolates RL from the environment change.
- The 60 eval tasks, 2 rollouts each, 8 analyses and 25 turns, the sampling of
  the run. Four halves, each saved as it finishes.
- Fixed in advance: step 17 is the reported model. No other step is swapped in.
- Main number: the mean reward difference, averaged by market over the 30
  markets, with its standard error. Also: never submitted, invalid, future
  data, and the reward of clean submissions.
- The earlier evals (0.39 at step 6, 0.53 at step 17, 20 analyses and 40 turns)
  go in the appendix, marked as not comparable.
- JarvisLabs, one 96 GB card, spot, about $3.20 of the $6.40 there. Needs the
  owner's go-ahead before renting. The machine is deleted afterwards.

## Contents

1. Headline, with one plot.
2. Setup: model, task, reward, GRPO and LoRA settings, hardware, cost.
3. Results: untrained against step 17 (table, error bars, by market).
4. Training, steps 1-17: reward, future data and invalid shares, output tokens,
   entropy, mismatch KL.
5. Decision log: what we saw, what we changed, what happened. Learning rate,
   length penalty, precision, `check` missing 48 of 72 future-data cases,
   rollouts per step, context room and eval budgets. Each entry links a commit,
   config or number. Only decisions a record supports.
6. Limits and next steps.
7. Appendix: configs, how to reproduce, one full example rollout.

## Files

- `results/training-35b/`: a per-step table and a per-rollout table (no raw
  traces), and the eval traces, as the other results folders hold them.
- `scripts/plot_training.py`: polars in, PNGs out to `assets/`. Every number in
  the report comes from these tables.
- The README's Training section, which now says that no model has been trained,
  is replaced by the headline, one plot and a link.

## Order

1. Merge PR #57.
2. Golden tests on `claude/check-lookahead`, then its PR.
3. PR for `claude/eval-budgets`.
4. Tables, plots, decision log and a draft with the headline left open.
5. The eval, once approved; then the headline, limits and README.

## Non-goals

More training, changes under `quantenv/` or `environments/`, a web page.

## Left to the builder

Plot styling, the choice of example rollout, wording.
