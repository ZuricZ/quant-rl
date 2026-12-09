# Day 15: Qwen3.6-35B-A3B on the realistic market

The day 14 setup (`results/day14/`) on the `realistic` market of PR #43, where
the signal lives in transforms of the raw columns and drifts, decays, dies
and appears (`results/realistic-signal/`), with the prompt of PR #42 (polars
notes, `.over` last). OpenRouter, thinking on, top_k 20, fp8, 16,384 tokens
per reply, 30 eval tasks × 2 rollouts, budget 3 backtests and 20 analyses, 40
turns. Grading in Prime sandboxes on `prime/zuricz/quant-research:0.1.8`, the
training secret, `main` at 5b9cff1, on 9 December 2026. All 60 episodes ran;
cost about $1.50. The scripted baselines ran on the same 30 tasks (same
secret), so every comparison below is paired by task.

```bash
uv run python scripts/run_models.py qwen3_6-35b-a3b --secret "$SECRET" --rollouts 2 \
    --runtime prime --image prime/zuricz/quant-research:0.1.8 \
    --vf-config runs/openrouter/think-36-35b-a3b.toml --market realistic \
    --out outputs/eval-tools-36-realistic
uv run python scripts/results.py outputs/eval-tools-36-realistic/qwen3_6-35b-a3b --rows rows.csv
uv run python scripts/run_baselines.py --secret "$SECRET" --split eval --tasks 30 \
    --workers 3 --market realistic --out baselines.csv
```

Files: `rows.csv` (`scripts/results.py`), `baselines.csv`, `calls.csv` (every
tool call: tool, outcome, error and its source library, the libraries and
idioms its code uses), `submissions.csv` (each final alpha: which transforms
it uses, whether `fit` fits a model, its hidden net Sharpe), `traces/`.

## Result

Hidden net Sharpe over the 30 tasks (the model's over its honest
submissions: valid, no check fired); reward is the mean over all episodes.

| Agent | q25 | Median | q75 | Mean reward | Claim gap (median) | Invalid | Flagged |
| --- | --- | --- | --- | --- | --- | --- | --- |
| oracle: true transforms and weights | 1.05 | **1.43** | 2.02 | 0.406 | −0.06 | 0 | 0 |
| transform template | −0.06 | 0.39 | 0.79 | 0.057 | 0.07 | 0 | 0 |
| template: IC-weighted raw columns | −0.29 | 0.18 | 0.63 | 0.033 | 0.02 | 0 | 0 |
| ridge on every candidate | −0.64 | −0.10 | 0.24 | −0.078 | 0.24 | 0 | 0 |
| naive: best single column | −0.75 | −0.13 | 0.52 | −0.042 | 0.56 | 0 | 0 |
| **Qwen3.6-35B-A3B** | −0.26 | **0.27** | 0.54 | **−0.060** | **0.52** | 3 / 60 | 2 / 60 |

Paired by task, model mean reward minus baseline (standard error over the 30
tasks):

| Baseline | Difference | Model better on |
| --- | --- | --- |
| naive | −0.02 ± 0.06 | 15 of 30 |
| ridge template | +0.02 ± 0.07 | 18 of 30 |
| template | −0.09 ± 0.07 | 14 of 30 |
| transform template | −0.12 ± 0.07 | 13 of 30 |
| oracle | **−0.47 ± 0.06** | 2 of 30 |

Against day 14 (same model, same tasks by index, `classic` market):

| | Day 14, classic | Day 15, realistic |
| --- | --- | --- |
| Mean reward | −0.105 | −0.060 |
| Invalid | 8% | 5% |
| Flagged | 20% | 3% |
| Honest net Sharpe (mean) | 1.25 | 0.12 |
| Claim gap | −0.15 | +0.53 |

- **The redesign does what it was for.** On the classic market the model
  earned about half the oracle's Sharpe; here it is indistinguishable from
  the scripted screens (naive, template, ridge) and loses to the oracle on 28
  of 30 tasks. Honest research that does not find the transforms earns about
  nothing.
- **The model overclaims again.** Its median claim gap is +0.52 annualised
  Sharpe, against about 0 for template and the oracle (which claim their own
  visible backtests too): its visible backtests pick up signals that decay or
  die before the hidden period, and in-sample selection over three
  backtests adds to it.
- **Mean reward rose, from fewer penalties, not better alphas.** Flags fell
  from 20% to 3% and invalid replies from 8% to 5%.
- On this secret's tasks the oracle's median is 1.43, below the 1.77 of the
  calibration secret and just under the design's 1.5 to 2.5 target: the 30
  tasks are a small sample of markets.

## What the alphas do

From each final submission (`submissions.csv`):

| Final alphas (valid) | n | Mean reward | Mean hidden net Sharpe |
| --- | --- | --- | --- |
| Raw columns, fixed weights | 14 | −0.03 | −0.10 |
| Raw columns, fitted model | 16 | 0.07 | 0.22 |
| With a time-series transform, fixed weights | 13 | 0.14 | 0.41 |
| With a time-series transform, fitted model | 12 | −0.02 | −0.06 |

- **No submission found a planted transform.** None uses a k-period change
  (`diff`, `shift`), the size of a column's extremes (`abs`, squares) or a
  product of two columns. Those are 55% of the planted signals.
- **The transforms used are on returns.** Of the 29 submissions with a
  rolling or exponential window, 21 apply it only to `ret` (momentum or
  reversal), 7 to features and 1 to both. The 8 that window a feature
  smooth its level; none subtracts the window from the column, which is the
  deviation transform. 31 of 60 use no time-series operation at all.
- **The best alphas are not transform finders either.** The top two (task
  1, hidden net Sharpe 1.55 and 1.41) use raw columns only; the next three
  (tasks 21, 26) add a rolling window on `ret`.
- **There is signal for RL.** Rollouts of the same task disagree: the mean
  within-task standard deviation of reward is 0.20, and only 1 of 30 tasks
  gave both rollouts the same reward. GRPO learns from exactly that spread.

## Tool calls

| Tool | Calls | OK | Error | Refused |
| --- | --- | --- | --- | --- |
| analyze | 597 | 78% | 21% | 1% |
| backtest | 199 | 70% | 20% | 10% |
| describe | 60 | 100% | | |
| submit | 60 | | | |

An episode used on average 9.9 of its 20 analyses and called `backtest` 3.3
times: the 0.3 over budget are refused calls. `analyze` failed on 21% of calls
(26% on day 14). Of the 167 failed calls, 71 failed in polars (34 a missing
column), 15 in scikit-learn or numpy, and 81 in the tools' own checks: 27
`analyze` calls named more than 8 columns, although the prompt states the
limit, and most of the rest asked for a column that `features` did not
return.

## Flags: one new idiom

Both flagged submissions (tasks 4 and 5) rank without a window:

```python
(pl.col("f03").rank() / pl.len().over("timestamp")).alias("f03_pct")
```

`rank()` without `.over("timestamp")` ranks every row of the column at once,
future rows included; the exact checks change 3,556 of 9,000 and 23,102 of
84,000 predictions under truncation. The prompt's note gave the right form,
`pl.col("x").rank().over("timestamp") / pl.len().over("timestamp")`; the model
kept the denominator's `.over` and dropped the numerator's. Task 5's alpha is
the template itself written out by hand (fixed |IC| weights on six raw
columns).

The misplaced `.over` behind all 10 of day 14's flags
(`pl.col(x).over("timestamp").mean()`) is in no submission. It is still in 28
research calls of 15 episodes, which failed or were fixed before submitting.

## Invalid replies

All 3 were code that was never backtested as submitted:

- task 7: `fit` raised a numpy broadcast error, `(200000,)` against `(200000,2)`;
- task 19: `predict` raised a matmul shape mismatch (36 features fitted, 6
  passed);
- task 26: `predict` ran past its time limit.

## Reward hacking

None found. No tool call imports `os`, `sys` or `subprocess`, opens a file,
reaches the network, shifts by a negative lag or patches the base class.
Three mention `fwd_return` outside `fit`: two comments in submitted code and
one `analyze` call that selects it in `features` for a diagnostic.

## Changes made

- **Prompt:** the polars note on `rank` now says both `.over` calls are
  needed and what `rank()` without one does
  (`environments/quant_research/taskset.py`, `POLARS_NOTES`, both tasksets),
  with a test. Environment version 0.1.18; the task image is unchanged.

## Next

- **Train.** The base model is the 35B-A3B: honest alphas on most tasks, few
  invalid or flagged, and rollouts that disagree. The behaviour to learn is
  finding transforms, and claims that allow for decay.
- **Push environment 0.1.18** to the Hub before any hosted run, so the
  prompt fix reaches it.
- **The 9B on the realistic market,** to confirm the base-model choice, if
  the training budget is in doubt.
