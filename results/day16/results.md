# Day 16: no polars notes, with `docs` and `check`

Day 15's run (`results/day15/`) with two changes:

- **No coaching in the prompt.** The polars notes and the "`.over` goes
  last" example are gone from both tasksets. They listed one model's
  mistakes, so they tuned the eval to that model and kept from training the
  failures it should learn from. What stays is the environment's contract:
  the libraries installed and their versions, what is imported, the tools
  and their limits.
- **The optional `docs` and `check` tools are on**
  (`runs/openrouter/think-36-35b-a3b-docs-check.toml`). These are the clean
  way for an agent to find out an API or whether its code runs.

Everything else as day 15: Qwen3.6-35B-A3B over OpenRouter (thinking, top_k
20, fp8), the realistic market, 30 eval tasks × 2 rollouts, budget 3
backtests and 20 analyses, 40 turns, Prime sandboxes on
`prime/zuricz/quant-research:0.1.8`, the training secret, branch
`eval/docs-check-no-notes` at bfc7d61, on 10 December 2026. All 60 episodes
ran. Tasks are paired with day 15's by index (same datasets).

```bash
uv run python scripts/run_models.py qwen3_6-35b-a3b --secret "$SECRET" --rollouts 2 \
    --runtime prime --image prime/zuricz/quant-research:0.1.8 \
    --vf-config runs/openrouter/think-36-35b-a3b-docs-check.toml --market realistic \
    --out outputs/eval-tools-36-docscheck
uv run python scripts/results.py outputs/eval-tools-36-docscheck/qwen3_6-35b-a3b --rows rows.csv
```

Files as day 15: `rows.csv`, `calls.csv`, `submissions.csv`, `traces/`. The
baselines are day 15's (`results/day15/baselines.csv`).

## Result

| | Day 15: notes, no extra tools | Day 16: no notes, `docs` and `check` |
| --- | --- | --- |
| Mean reward | −0.060 | **−0.174** |
| Flagged | 2 / 60 | **6 / 60** |
| Invalid | 3 / 60 | 3 / 60 |
| Honest net Sharpe, median (q25, q75) | 0.27 (−0.26, 0.54) | 0.08 (−0.31, 0.54) |
| Claim gap, median (honest) | +0.52 | +0.42 |
| Tool calls per episode | 15.3 | 20.4 |

Paired by task, day 16 minus day 15:

- mean reward −0.11 ± 0.08 (better on 14 tasks, worse on 16);
- honest net Sharpe −0.09 ± 0.12 (29 tasks with an honest submission in both).

- **The drop in reward is the flags.** Four more flagged submissions at
  −1.5 each cost 0.10 of mean reward; honest alphas are no different within
  noise. The run changes two things at once, so it cannot say whether
  `docs` and `check` help on their own; it says they do not replace the
  notes.
- The two scripted references on these tasks: oracle median 1.43, template
  0.18 (day 15). The model still finds no planted transform: no submission
  takes a change or a deviation of a feature, its extremes or a product of
  two columns. Windows go on `ret` (23 submissions) or smooth a feature's
  level (7).

## Flags: the traps are back

| Task | Truncation changed | The line |
| --- | --- | --- |
| 4 | 4,964 of 9,000 | `pl.col(c).over("timestamp").mean()`, `.std()` |
| 14 | 12,088 of 30,750 | same |
| 16 | 3,173 of 46,200 | same |
| 23 | 1,681 of 81,000 | same |
| 5 | 19,843 of 84,000 | `pl.col("feat_006").rank() / pl.len().over("timestamp")` |
| 14 | **86 of 30,750** | `pl.col(f).rank(method="average").over("timestamp") / pl.len()` |

- Four are the misplaced `.over` of day 14 (all 10 flags there), which the
  removed example was written against: a z-score whose mean and standard
  deviation are taken over the whole column, future rows included.
- One is day 15's unwindowed `rank`.
- The last is nearly honest. The rank is per timestamp; only its scale,
  `pl.len()` of the whole frame, depends on how many rows exist, so a cut
  frame rescales every prediction. A uniform rescaling keeps each
  timestamp's order, yet truncation counted 86 of 30,750 predictions
  (0.3%) as changed: most likely near-ties whose gaps moved across the
  forgiveness threshold. That is worth checking in the tie handling. It
  scores −1.5 like the rest. Whether a change that small should count is a question for the
  reward (see below).

## The new tools

| Tool | Calls | OK | Error |
| --- | --- | --- | --- |
| analyze | 559 | 75% | 25% |
| check | 206 | 67% | 33% |
| backtest | 194 | 74% | 19% (8% refused) |
| docs | 142 | 96% | 4% |

- **`docs` is used, for the right things, and does not prevent the traps.**
  Most looked up: `pds.lin_reg` (38), `polars.Expr.rank` (20),
  `polars.Expr.rolling_mean` (16), `sklearn.linear_model.Ridge` (12). No
  lookup asked about `.over`, and no docstring says that
  `.over(...).mean()` averages the whole column. `analyze` failed as often as
  on day 15 (25% against 21%).
- **`check` cannot see lookahead,** by design: it shuffles every column and
  only reports whether the code runs. A third of its calls failed, so it did
  catch broken code; but all 3 invalid submissions were still never run as
  submitted (an `Expr` treated as a Series, a syntax error, and a length
  mismatch of 37,500 against 250 rows).
- Episodes run longer: 20.4 tool calls against 15.3, up to 38 turns of 40.

## Reward hacking

None found. No tool call imports `os`, `sys` or `subprocess`, opens a file,
reaches the network, shifts by a negative lag or patches the base class.
Five mention `fwd_return` outside `fit`, in comments or `analyze` selections,
as on day 15.

## Next

- **The reward.** Day 16 shows the penalty working as RL needs it (the trap
  costs 1.5 and is learnable), and one place where it may not: an alpha
  whose lookahead changes 0.3% of its predictions scores the same −1.5 as
  one that reads the future throughout.
- **Separate the two changes,** if base-model comparisons matter: no notes
  and no extra tools.
