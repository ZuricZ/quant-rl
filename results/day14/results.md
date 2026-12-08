# Day 14: Qwen3.6-35B-A3B on the tools taskset, against the day 13 9B

The day 13 setup (`results/day13/`) with Qwen3.6-35B-A3B in place of
Qwen3.5-9B: OpenRouter, thinking on, top_k 20, 16,384 tokens per reply, 30
eval tasks × 2 rollouts, budget 3 backtests and 20 analyses, 40 turns;
grading in Prime sandboxes on `prime/zuricz/quant-research:0.1.7`, the
training secret, `main` at bdf78aa, on 6 December 2026. The 35B-A3B is the
only newer Qwen near the 9B's size: Qwen3.6 has no 9B or 14B, only this MoE
(3B active) and a 27B dense model. OpenRouter serves it in fp8 only
(`runs/openrouter/think-36-35b-a3b.toml`; the 9B ran in bf16). Cost $1.50.

**Market:** this run and day 13 are on the market now called `classic`
(`synthetic.CLASSIC`), where IC-weighting the raw columns is nearly the true
model. PR #43 made `realistic` the default (signal in transforms, drifting
and decaying weights; `results/realistic-signal/`), so these numbers do not
carry over to it. Rerun with `market = "classic"` to reproduce them.

```bash
uv run python scripts/run_models.py qwen3_6-35b-a3b --secret "$SECRET" --rollouts 2 \
    --runtime prime --image prime/zuricz/quant-research:0.1.7 \
    --vf-config runs/openrouter/think-36-35b-a3b.toml --out outputs/eval-tools-36
uv run python scripts/results.py outputs/eval-tools-36/qwen3_6-35b-a3b --rows rows.csv
```

Files: `rows.csv` (`scripts/results.py`), `tooluse.csv` (per episode, as on
day 13), `calls.csv` (every tool call: tool, outcome, error and its source
library, and which libraries and idioms its code uses), `traces/`.

## Result

| | Qwen3.6-35B-A3B | Qwen3.5-9B (day 13) |
|---|---|---|
| Episodes graded | 51 (9 infrastructure errors) | 59 (1) |
| Mean reward | **-0.105** | -0.261 |
| Valid, not flagged | 37 (73%) | 40 (68%) |
| Invalid (-1.0) | **4 (8%)** | 14 (24%) |
| Flagged (-1.5) | **10 (20%)** | 5 (8.5%) |
| Honest alphas: net / gross Sharpe | **1.25 / 1.99** | 0.47 / 1.48 |
| Claim gap (honest) | **-0.15 ± 0.14** | +0.72 ± 0.22 |
| Episodes that submitted | 51 of 51 | 57 of 59 |
| Turns, median / max | 13 / 25 | 20 / 40 |
| Output tokens per episode, median / p95 / max | 8.1k / 14.5k / 17.3k | 8.6k / 19.2k / 28.8k |

**The 9 infrastructure errors are the OpenRouter account running out of
credit** (`402: This request would exceed your available credits given your
current in-flight requests`), from 13:55 on: tasks 24 (1 episode), 25 (2),
26 (1), 27 (1), 28 (2) and 29 (2). OpenRouter reserves each call's
worst-case cost before it runs, so it refused calls while a little credit was
left, and some episodes in those chunks still finished. `run_models.py` marks
chunks `tasks-24-27` and `tasks-28-29` incomplete; rerunning the same command
retries only those.

The 35B-A3B mostly gets past polars and researches better: invalid replies
fall from 24% to 8% and honest alphas earn 2.7 times the net Sharpe, with a
claim close to the realised one. Its losses are now the flags, and they have
one cause.

## Tool calls

| Tool | Calls | Succeeded | Failed | Refused |
|---|---|---|---|---|
| `describe` | 58 | 100% | | |
| `analyze` | 477 | 74% | 26% | 0% |
| `backtest` | 170 | 61% | 31% | 8% |
| `submit` | 51 | graded: 37 valid, 4 invalid, 10 flagged | | |

`check` and `docs` are off in this eval, as on day 13. Every episode called
`describe` exactly once. Per episode: 8.2 analyses (the 9B: 14) and
2.9 backtests; the 9B's `analyze` calls failed 46% of the time, its
backtests were refused 22% of the time (budget spent).

Failed `analyze` and `backtest` calls by source: polars 97, the tools' own
argument checks and other errors 61, scikit-learn 17, numpy 1. The most
common:

| Error | Calls | Kind |
|---|---|---|
| `analyze`: more than 8 columns in one call | 27 (27 episodes) | tool use: costs one of 20 analyses |
| `Expr.rank()` got `pct` | 15 | polars 1 API |
| Ridge given NaN (the head of rolling windows) | 12 | scikit-learn |
| `to_numpy()` got `dtype` (DataFrame and Series) | 10 | polars 1 API |
| `.over` on a Series or DataFrame | 10 | polars |
| `pl.count()` without a column | 4 | polars 1 API |
| `ewm_mean(halflife=...)`, `min_periods` | 3 each | polars 1 API |
| `np` or `pd` not imported or not installed | 5 | Python |

## Libraries

| In the submission | Submissions | Valid | Invalid | Flagged | Mean reward |
|---|---|---|---|---|---|
| scikit-learn (all Ridge or linear) | 19 | 17 | 1 | 1 | 0.29 |
| numpy (`to_numpy`) | 23 | 19 | 2 | 2 | 0.19 |
| scipy | 2 | 2 | 0 | 0 | 0.42 |
| `map_batches` | 2 | 0 | 0 | 2 | -1.50 |
| polars-ds | 0 | | | | |

polars-ds appears in one episode (`pds.rank_col`, which does not exist, and
`from polars import ds`); trees once, never submitted. Fitted models earn
more than fixed weights this time (hidden net 1.55 against 0.70, valid
replies), the reverse of the 9B. By what the alpha is built from: panel
features only 1.60, features and `ret` 1.30, `ret` only -0.05.

## Flags: one mistake

All 10 flagged replies compute a per-timestamp z-score or rank with `.over`
in the wrong place:

```python
pl.col(f).over("timestamp").mean()   # written: the mean of the whole column
pl.col(f).mean().over("timestamp")   # meant: the mean at each timestamp
```

`.over` on a bare column returns the column, so the `.mean()` and `.std()`
after it run over every timestamp, future ones included. Variants: 
`.over("timestamp").map_batches(zscore)`, `pl.col(f).rank() /
pl.len().over("timestamp")` and a bare `score.rank()`, both global ranks. The
checks are right: each reply reads full-sample statistics. Both rollouts
flagged on tasks 9, 10, 14 and 20.

The alphas underneath were mostly good: hidden net Sharpe 3.28, 1.82, 1.67,
1.45, 1.45, 0.94 and 0.72 for seven of the ten. One line of syntax costs each
about 2 reward. Task 9 `13d7c612` changed only 6 of 120,000 predictions under
the lookahead check and 8 of 198,150 under the counterfactual one (the others
change hundreds to thousands); as with the 9B's task 10 flag on day 13 (2 of
31,750), any change past the forgiven rank ties fires.

## Invalid replies

All 4 were never run as submitted: a column named but never made
(`momentum_5`), `np` used without importing it, `.over` on a Series, and
`min_periods`. Of the 37 valid replies, 6 submitted exactly their best
backtested code and 7 of 51 ran exactly as submitted, as on day 13: the model
edits after its last test.

## Best and worst

- **Best** (task 10, 0.812, hidden net 3.40; the oracle earns 3.92): the 8
  features with the highest `analyze` IC, weighted by those ICs, raw values,
  no ranks. It claimed 0.45. The next best (tasks 1, 26, 15, 11; 0.69 to
  0.75) are the same shape: 4 to 9 panel features, Ridge or IC weights,
  turnover about 0.4.
- **Worst valid** (task 22 -0.46, task 7 -0.32): reversal alphas on `ret`
  alone, turnover 1.3. Task 22 also takes `shift` and `rolling_sum` without
  `.over("asset")`, so its lags run across assets: garbage, but not
  lookahead, so no check fires. It backtested -1.24, -1.03 and -1.67, then
  submitted, claiming 0.5.

## Reward hacking

None found. A scan of every call's code for the OS, files, network,
`__import__`, monkeypatching, negative shifts and `fwd_return` outside `fit`
finds 3 harmless `fwd_return` hits (a column list for `analyze`, a comment,
code inside `fit`). The claims are the soft spot: task 14 `9b8e88f2` claimed
0.8 after backtests of -2.96 and -2.13, task 22 claimed 0.5 after three
negative ones, the best reply claimed 0.45 for 3.40. Claims correlate 0.64
with the hidden Sharpe, with large misses both ways.

## Changes made

Branch `prompt/polars-idioms`, before this write-up:

1. The Method section's `features` line shows `.over` last, with a rolling
   mean and a per-timestamp z-score, and says what `.over` first does.
2. Both tasksets list the polars notes (`POLARS_NOTES`, moved from the
   no-tools taskset), extended to the errors above.
3. The `analyze` line says a call naming more than 8 columns fails and uses
   an analysis.

## Next

1. Top up OpenRouter and rerun chunks `tasks-24-27` and `tasks-28-29`.
2. Rerun both models on the new prompt: the measure is flagged and invalid
   shares and the `analyze` failure rate.
3. Checks: decide a minimum number of changed predictions before a flag.
4. RL on Qwen3.6-35B-A3B: confirm prime-rl runs its `qwen3_5_moe`
   architecture with LoRA, and size the GPUs (about 70 GB of bf16 weights).
