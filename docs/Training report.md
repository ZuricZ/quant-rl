# Training a 35B model to do quant research

*Draft. The headline and the results section wait for the eval described in
[Results](#results).*

Qwen3.6-35B-A3B, a mixture-of-experts model, trained with GRPO and LoRA on this
repository's environment: it researches a simulated market with tools, submits
a trading alpha as code, and is paid only for what the alpha earns on data that
did not exist while it worked.

**Headline: to fill in after the eval.** Step 17 against the untrained model,
on 60 held-out tasks.

What worked:

- **The whole loop runs.** 17 GRPO steps and 728 trained rollouts, each an
  episode of about 15 turns with real tool calls, code execution and hidden-data
  grading, on rented machines with two 96 GB GPUs.
- **Reading the rollouts found the largest problem, and a small fix nearly
  removed it.** 18% of rollouts used future data in steps 1–6, and 2% in steps 7–17,
  after the `check` tool began to warn about it. The environment gets the
  credit for that, not RL.
- **The reward held.** Every rollout caught using future data scored 0, so the
  policy was never paid for one.

![Mean training reward by step, for all rollouts and without those that used future data](../assets/training_reward.png)

## Setup

| | |
| --- | --- |
| Model | Qwen3.6-35B-A3B, bf16 |
| Task | `quant-research`, economic market with research briefs, `docs` and `check` tools on |
| Budgets per episode | 8 analyses, 3 backtests, 25 turns, 40,000 tokens of context |
| Reward | logistic of the hidden net Sharpe, in (0, 1); 0 if invalid or caught using future data |
| Algorithm | GRPO, 8 rollouts per task, with a small penalty on tokens |
| LoRA | rank 8, alpha 32, learning rate 5e-5, no weight decay |
| Batch | 32 rollouts a step (40 at step 5), then 48 from step 7 |
| Steps | 17 of the 30 planned |
| Software | [prime-rl](https://github.com/PrimeIntellect-ai/prime-rl) at ae84c92, vLLM, [verifiers](https://github.com/PrimeIntellect-ai/verifiers) |
| Hardware | two 96 GB GPUs: one trains, one serves; rollouts run on the machine's CPUs |
| Cost | *to fill in* |

An episode goes as in the [README](../README.md#how-an-episode-works): the model
reads a market description and a one-paragraph research idea, tests features
with `analyze`, runs up to 3 backtests, and submits one Python class. A fresh
container then runs that class on 5,000 unseen periods. Some ideas are wrong on
purpose, so following the brief blindly does not pay.

Train and eval tasks never share a dataset.

## Results

**To fill in after the eval.** The design was fixed before running it:

- The untrained model against step 17, both with today's `check` and prompt, so
  the comparison isolates RL from the change made at step 7.
- 60 eval tasks, 2 rollouts each, with the training budgets and sampling. One
  vLLM server holds both models.
- Step 17 is the reported model whatever it scores. No other step is swapped in.
- The main number is the mean reward difference over the 30 markets, with its
  standard error, which should be about 0.05: a gain under about 0.1 would not
  show clearly.

| | Untrained | Step 17 | Difference |
| --- | --- | --- | --- |
| Mean reward | | | |
| Reward of valid, honest submissions | | | |
| Never submitted | | | |
| Invalid | | | |
| Used future data | | | |

## Training, steps 1–17

The same weights carry through all 17 steps. Three things changed at step 7,
where the plots have a dashed line:

1. **`check` and the prompt.** `check` now reruns the code with later rows
   removed and says if a prediction changes. The prompt shows where polars'
   `.over` goes.
2. **The batch**, from 32 to 48 rollouts.
3. **The optimizer**, which started fresh.

| Mean over steps | Steps 1–6 | Steps 7–17 |
| --- | --- | --- |
| Reward | 0.46 | 0.60 |
| Used future data | 18% | 2% |
| Invalid | 13% | 10% |
| Output tokens per rollout | 13,519 | 12,423 |

**The jump at step 7 comes from the environment change, not from RL.** The
clearest view is the 46 tasks trained on in both stages (the task list started
again at step 7):

| Same 46 tasks | Steps 1–6 | Steps 7–17 | Difference (± s.e.) |
| --- | --- | --- | --- |
| All rollouts | 0.47 | 0.61 | +0.14 ± 0.03 |
| Without future data | 0.58 | 0.62 | +0.04 ± 0.02 |
| Valid and honest only | 0.67 | 0.68 | +0.01 ± 0.02 |

Most of the gain goes away once the rollouts that used future data are left
out. The quality of honest alphas did not measurably move. What remains also
mixes the new prompt with six steps of training on the same tasks, so it is not
clean evidence of learning.

**Within each stage the reward does not rise; it drifts down**, from 0.71 over
steps 7–9 to 0.58 over steps 15–17. Each step draws other tasks, 4 to 6 of them,
and tasks differ a lot in difficulty, so the curve is noisy and cannot settle
whether the model learned. That is what the eval is for.

![Future data, invalid submissions, output tokens, turns, entropy and mismatch KL by step](../assets/training_signals.png)

Entropy stayed between 0.10 and 0.13, so the policy did not collapse, and
rollouts did not grow longer. Two signals need watching in a longer run. Invalid
submissions rose from 5% of a batch over steps 7–9 to 16% over steps 15–17. The
mismatch KL, the gap between the trainer's and vLLM's probabilities, rose from
0.002 to 0.008.

## Decision log

What we saw, what we changed, and what happened. Source notes:
[`decisions.md`](../results/training-35b/decisions.md).

1. **An adapter that did not train.** In a first test the adapter stayed
   near zero: with full offload, prime-rl copied it to the
   optimizer before initialising it, then wrote the copy back. We patched the
   order (67ecba0) and added a guard that stops the machine if the first trained
   adapter has not changed (8fab78f). *A run can look healthy and learn nothing;
   check the weights.*
2. **A model that did not fit.** In fp32 the model needs about 140 GB. In bf16 it
   takes about 70 GB, and the optimizer keeps fp32 copies of the adapter only,
   so small updates are not rounded away (65ce93b).
3. **A length penalty below the noise.** Tokens are the cost of a rollout. The
   penalty is 3.4e-6 per token of cost (output plus a quarter of input), set to
   stay smaller than the spread of honest rewards, so that it never outweighs
   doing the task well (ec1f892). On average it took 0.06 off the reward.
4. **Smaller budgets for training.** 40,000 tokens of context, 8 analyses and 25
   turns, for trainer memory and rollout time (e277401, ef8590a).
5. **`check` said "ok" to code that used future data.** Reward fell over steps
   1–6, so we read the failures. 72 of 421 rollouts were flagged, and in 48 of
   the 72 `check` had just approved the code. The common mistake was one polars
   idiom, `x.over("timestamp").mean()`, a mean over all dates. The new `check`
   caught 66 of those 72 on replay and wrongly flagged 1 of 60 clean ones
   (57ad351). From step 7, 17 of 688 rollouts were flagged. *The tool was
   teaching the wrong lesson.*
6. **More rollouts a step.** From step 7, 6 tasks a step instead of 4, for less
   noisy updates.
7. **An eval that tested the wrong thing.** The evals during training kept the
   default 20 analyses and 40 turns with the same 40,000 tokens of context. At
   step 17, 16 of 60 rollouts never submitted, against 38 of 688 in training
   (steps 7–17): 14 had filled the context. The eval now uses the training
   budgets (0bfc6ae).

One finding was left alone on purpose. `submit` is final: submitting code that
was never run in that exact form scores 0 if it breaks. The model has the tools
to check first, and learning to use them is part of the task.

## Limits and next steps

- **17 small steps, one run, one seed.** That is little training for a 35B
  model. A bigger training budget is the next experiment; this run does not
  show how much it would bring.
- **Simulated data.** The market is built to be realistic, but it is a
  simulator.
- **The step 7 change is not separable** into its three parts.
- **The eval detects only large effects**, about 0.1 in reward. More rollouts
  per market would sharpen it.

## Appendix

### Reproduce

Every number about training comes from `results/training-35b/`, except those
the decision log takes from the source notes. This prints the tables and draws
the plots:

```bash
uv run python scripts/plot_training.py
```

- Training config:
  [`runs/prime-rl/selfhosted/lora-35b-economic.toml`](../runs/prime-rl/selfhosted/lora-35b-economic.toml).
  It shows the first stage's 32 rollouts a step and the 30 planned steps.
- Eval configs: [`eval-35b-economic.toml`](../runs/prime-rl/selfhosted/eval-35b-economic.toml)
  and [`serve-35b-eval.toml`](../runs/prime-rl/selfhosted/serve-35b-eval.toml).
- Setup and commands: [`Self-hosted RL.md`](Self-hosted%20RL.md).

The run used spot machines and resumed from saves.

`steps.csv` covers the trained batches. `rollouts.csv` holds every finished
rollout, some never trained on, so its means differ slightly. Its `flagged`
column counts any check that fired (72 and 17 train rollouts in the two stages),
`future_data` slightly fewer (70 and 16).

### Earlier evals

Not comparable with the results above: they gave the model 20 analyses and 40
turns, and there is no untrained model in that setup. One rollout per task.

| | Step 6 | Step 17 |
| --- | --- | --- |
| Tasks finished | 45 of 60 | 60 of 60 |
| Mean reward, all finished | 0.39 | 0.53 |
| Never submitted | 20 | 16 |

On the same 45 tasks the difference is +0.14 ± 0.08, or +0.11 ± 0.08 averaged
over the 30 markets. On the 16 tasks where both submissions were clean it is
+0.02 ± 0.03.

### One rollout

Eval task 29 at step 17, from the earlier evals: 11 turns, reward 0.93. The full
trace is id `811c9b2161c348e89678a465a96cd530` in
[`results/training-35b/traces/`](../results/training-35b/traces).

1. **The brief** suggests industry momentum: rank industries by their 272-day
   return and hold the top third.
2. **Analyses 1–4.** The first fails on a misplaced `.alias`, and the model fixes
   it. Industry momentum turns out weak (rank IC 0.0088 ± 0.0037). Analyst
   revisions are stronger and steady in every year (0.0125 ± 0.0013), followed
   by cash-flow yield (0.0098 ± 0.0027).
3. **Backtest 1.** A fixed mix of analyst revisions, cash-flow yield and 60-day
   momentum: net Sharpe 2.54 ± 0.41.
4. **Backtests 2 and 3.** A ridge regression on the same idea crashes, then
   reaches 1.36 ± 0.41 with four times the turnover.
5. **The choice.** The model returns to the simpler mix, runs `check` on it ("uses
   no later rows"), looks at industry momentum once more and leaves it out.
6. **Submission.** It claims a Sharpe of 2.0, below its backtest. The hidden
   periods give 1.64.

```python
score = (df["analyst_rev_z"] * 0.5 +
         df["cf_yield_z"] * 0.3 +
         df["mom_60d_z"] * 0.2)
```
