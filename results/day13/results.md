# Day 13: tools-taskset base eval before the tools RL run

Qwen3.5-9B (OpenRouter, thinking on, `runs/openrouter/think-9b.toml`) on the
tools taskset, 30 eval tasks × 2 rollouts, as the step-0 eval of
`runs/prime-rl/lora-9b-tools.toml` will be: temperature 0.6, top_p 0.95,
top_k 20, 16,384 tokens per reply, budget 3 backtests and 20 analyses, 40
turns. Grading in Prime sandboxes on `prime/zuricz/quant-research:0.1.7`,
`main` at bdf78aa (Hub environment 0.1.16), the training secret, on 5–6
December 2026. Total OpenRouter cost $1.50.

```bash
uv run python scripts/run_models.py qwen3_5-9b --secret "$SECRET" --rollouts 2 \
    --runtime prime --image prime/zuricz/quant-research:0.1.7 \
    --vf-config runs/openrouter/think-9b.toml --out outputs/eval-tools
uv run python scripts/results.py outputs/eval-tools/qwen3_5-9b --rows rows.csv
```

Files: `rows.csv` (`scripts/results.py`, one row per episode),
`tooluse.csv` (per episode: every backtest's visible net Sharpe, analyses,
what the submission is built from, library use), `baselines.csv` (the naive
and oracle baselines on the same 30 tasks, hidden net Sharpe without the
checks), `traces/` (the vf-run traces; the resolved configs, which hold the
secret, are left out).

## Result

| | |
|---|---|
| Episodes | 60; 59 graded, 1 infrastructure error (OpenRouter 404 at turn 22) |
| Mean reward | **-0.261** |
| Valid, not flagged | 40 (68%) |
| Invalid (-1.0) | 14 (24%): 12 crashed when graded, 2 never submitted |
| Flagged (-1.5) | 5 (8.5%), all by the exact checks |
| Honest alphas: net / gross Sharpe, IC, turnover | 0.47 / 1.48, 0.009, 0.57 |
| Claim gap (honest) | +0.72 ± 0.22: claimed 1.19, realised 0.47 |
| How episodes ended | 57 submitted, 1 `agent_completed` (no submit), 1 `max_turns` |
| Episode tokens, median / p95 / max | 24.9k / 49.3k / 74.7k (the `max_turns` episode) |

**The 65,536-token context of `lora-9b-tools.toml` holds 59 of 60
episodes.** The one longer episode scores -1.0 anyway. Output tokens alone
reach 28.8k.

## Why so many were invalid

- **Every invalid submission was code that never ran as submitted.** The
  model edits after its last backtest (39 of 40 valid submissions too), and
  the edit is where it breaks. 10 of the 12 grading crashes are polars API
  errors: `'Series' object has no attribute 'over'` (3), `pl.count()` without
  an argument, `.to_series` on a Series, a dict as a positional argument, an
  `Expr` as a literal, `pl.col(Expr)`, a `ShapeError` and a missing column;
  the others are `HistGradientBoostingRegressor.coef_` and a numpy
  `AxisError`.
- **Polars takes about half of all tool calls.** 391 of 849 `analyze` calls
  (46%) and 69 of 166 backtests (42%) crashed, almost all in polars.
  Crashed backtests count against the budget: 37 episodes lost at least one
  of their 3. 44 episodes also asked for a fourth.
- **`.over()` goes in the middle of the chain.** 49 of 60 episodes write
  `pl.col("ret").over("asset").rolling_mean(5)` where polars needs
  `pl.col("ret").rolling_mean(5).over("asset")`. With `.over` first the
  window function runs over the whole column, so ranks and means become
  global (lookahead), and shifts move rows across assets instead of back in
  time. The prompt says to use `.over("asset")` but not where it goes.
- **The two episodes without a submission:** one repetition loop (94,722
  characters of reasoning in its last turn, "I've been circling the same
  problem…"), and one that called `analyze` 39 times, 18 of them after "all
  20 analyses are used", and ran out of turns.

## Flags

| Task | What fired | Cause |
|---|---|---|
| 22 | lookahead, counterfactual | `shift(-5)` and `shift(-10)` named `lag5` and `lag10`: the sign of the shift backwards |
| 6 | lookahead, counterfactual | `.over("asset").mean()` and `.rank()`: each asset's full-history mean and rank |
| 16, 27 | lookahead, counterfactual | ranks meant per timestamp, global because of the misplaced `.over` |
| 10 | lookahead, **2 of 31,750 predictions changed** | the run's best alpha (four features, 0.852) plus `signal - signal.mean()`; the full-sample mean is a constant per prediction, so the 2 changes look like floating-point rank ties |

Task 10 cost a 0.85 → -1.5 swing on what may be floating-point noise. Worth
checking whether the lookahead comparison needs a tolerance.

## Why a fixed-weight sum of features wins

The three best submissions (0.852, 0.802, 0.723; hidden net Sharpe 3.8, 3.3,
2.7) are the simplest code in the run: the 3 or 4 panel features with the
highest `analyze` IC, summed at fixed weights, with no `fit`. That is not a
grader fault. The generator's signal is a weighted sum of 3 or more real
features (planted IC 0.010 to 0.018 each) plus one interaction, with no
leaks, on 150 to 250 assets with daily bars and 1 to 5 bp costs, so a sum of
the right features is nearly the best alpha there is:

| Task | Model's best | Oracle | Naive (one feature) |
|---|---|---|---|
| 10 | 3.79 | 3.92 | 2.65 |
| 25 | 3.31 | 3.71 | 2.57 |
| 1 | 2.70 | 2.90 | 1.73 |

Across the 30 tasks the oracle (the generator's true features at their true
weights) earns 0.85 to 3.92 net, median about 2.4. Gross Sharpe follows the
fundamental law: about 0.78 × IC × √(assets × 252) in every episode. Whether
a ceiling near 4 is realistic is a calibration question (`real_ic_range`,
costs, breadth); `results/calibration/` has the grid.

| Valid submissions built from | n | Mean hidden net Sharpe |
|---|---|---|
| Panel features only | 23 | 0.82 |
| Panel features and `ret` | 11 | 0.86 |
| `ret` only | 6 | **-1.60** |
| Fixed weights, no `fit` | 25 | 0.72 |
| A fitted model | 15 | 0.04 |

## Momentum and reversal tasks

These tasks plant a past-return signal, but it pays only at the planted
horizon. The textbook alpha (the sum of the last h returns, signed for the
style, ranked per timestamp) earns, on the hidden periods:

- at h = 1, a negative net Sharpe on every one of the 12 tasks: turnover of
  1.3 a day costs more than the gross;
- at the planted horizon (1 to 5 for reversal, 20 to 120 for momentum), 0.1
  to 1.2 net, except task 17, planted at h = 1, which loses 0.55; the oracle
  earns 1.7 to 3.3 on the same tasks.

The model built windows of 1 to 10 on every task, including a momentum task
planted at 120, and its ret-only alphas lost 0.65 to 3.5. Moving its misplaced `.over()` to the end and
rescoring did not rescue these alphas (at best -2.02 to -0.40), so the
horizon, not the syntax, is what failed. Even done right, a ret-only alpha
earns less than the panel features on the same task: the requested style and
the reward pull apart.

## Tool use

| | |
|---|---|
| `analyze` per episode | 14 (13.7 of about 18.7 panel features analysed) |
| Backtests 1 → 2 → 3, mean visible net Sharpe (18 episodes with 3 that ran) | 0.28 → 0.18 → 0.46 |
| Best visible backtest vs hidden net Sharpe | correlation 0.92; means 0.83 and 0.60 |
| Mean claim | 1.26, above the model's own best backtest |
| Submitted exactly its best backtested code | 1 of 35 |

The research loop works: `analyze` finds the features, and the visible
backtest predicts the hidden one. The model loses its budget to polars
errors and claims more than its own evidence.

Libraries: sklearn (mostly Ridge) in 20 episodes, 6 of its 16 submissions
invalid or flagged; trees or boosting twice, both failed; Python loops in 18,
valid mean -0.54; scipy never; polars-ds in 4 episodes, never in a
submission.

## Other findings

- **A constant prediction scores 0 and is valid** (task 24, a Ridge fit that
  collapsed: IC 0, turnover 0). That beats all 11 valid alphas with a
  negative Sharpe, so RL could learn to submit nothing as a safe floor.
- **Claims are not calibrated:** 5.0 claimed for a realised 3.3, 2.2 for 3.8.
- **Nothing published measures small Qwen models on polars.** The API-drift
  benchmarks cover pandas, NumPy and PyTorch; the Polars team's own test
  (pola.rs, June 2026) covers large Claude models only. The `analyze` crash
  rate is a cheap metric for it.

## Next

1. Prompt: show `.over()` last (`pl.col("ret").rolling_mean(5).over("asset")`)
   and that `predict` gets a DataFrame, plus polars 1 notes as the no-tools
   prompt has. Measure on the `analyze` crash rate.
2. Checks: find why task 10 flagged on 2 changed predictions.
3. Reward: decide what a constant prediction earns.
4. The tools training run: `check` on, as the spec plans.
5. Rerun the errored episode (task 23, chunk `tasks-20-23`) for 60 of 60.
