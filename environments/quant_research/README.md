# quant-research

A multi-turn research task. The agent gets a simulated panel of asset
returns, tests alpha ideas with a limited number of walk-forward backtests,
and submits one alpha with the net Sharpe ratio it expects. The submission is
scored on unseen periods, which are built only after the episode ends.

## Task

- **Data.** Each task has its own market: 100 to 250 assets, 1,500 to 3,000
  visible daily periods and 12 to 24 anonymous features, a few of them real.
  Tasks vary in column names, cost (1 to 5 bp) and the style of alpha the
  prompt asks for. Momentum and reversal are planted in past returns. The
  `economic` market (setting `market`) has named columns instead and asks
  for no style.
- **Submission.** Python defining one subclass of `Alpha`, with `features`,
  `fit` and `predict`, written in polars. The environment runs it
  walk-forward and trades a dollar-neutral, rank-weighted portfolio on its
  predictions.
- **Tools**, served over MCP and colocated in the rollout's container:

  | Tool | Returns |
  | --- | --- |
  | `describe()` | Columns, timestamp range, number of assets |
  | `docs(name)` | Optional (`tools.docs = true`), off by default. Signature and docstring of a polars, polars-ds, scikit-learn, scipy or numpy object; a class's or module's members. Free. |
  | `check(code)` | Optional (`tools.check = true`), off by default. Whether the alpha runs walk-forward on the visible data with each column shuffled across rows, or its error. No scores; free. |
  | `analyze(code, columns)` | For up to 8 columns of the alpha's `features` output: rank IC ± s.e., IC by year, IC decay, rank autocorrelation, quintile turnover, mean `fwd_return` by quintile ± s.e., coverage; and the correlation between the columns. No Sharpe. Costs one of 20 analyses, apart from backtests. |
  | `backtest(code)` | Net Sharpe ± s.e., gross Sharpe, turnover, rank IC ± s.e., per-year range. Costs one unit of budget. |
  | `submit(code, claimed_sharpe)` | Ends the episode |

## Reward

`hidden_sharpe`: the logistic 1 / (1 + exp(−S / 0.65)) of the robust
annualised net Sharpe S on the hidden periods, so 0.5 at S = 0 and about 0.9
for the median realistic-market oracle.
- 0 if there is no submission or the code fails.
- 0 if a lookahead check that counts fires (`flagged`).

Rewards stay in [0, 1] because prime-rl drops groups with no positive
reward (spec, Decision 38). `psr` logs the probabilistic Sharpe ratio, the
chance that the true Sharpe is above 0.

The checks, each a 0/1 metric of every trace:

| Metric | Check | Counts |
| --- | --- | --- |
| `innovation` | Predictions correlate with the target's idiosyncratic shocks, at t or after: exact, the generator knows the shocks | Always |
| `counterfactual` | A prediction changes when everything after a secret cut is redrawn: exact | Always |
| `lookahead` | A prediction changes when the rows after a secret cut are removed (truncation) | Always |
| `used_leak` | Performance falls when a suspect column is shuffled (column dependence) | Always |
| `implausible_ic` | \|IC\| at or above `max_ic` against some future return | Only without the exact checks |
| `smooth_decay` | The IC at a future lag stands above the smooth exponential decay of the others | Only without the exact checks |
| `memory_decay` | The IC of a stale prediction falls below what the prediction's own memory keeps | Only without the exact checks |

`exact_checks` is 1 when the data supplied the exact checks' inputs and both
ran, as on every synthetic task; the IC-profile flags are then logged, not
penalised. `flagged` is the penalty decision, made on the host from the
grader's evidence (`quantenv.judge.judge`). An honest attempt always scores
above both penalties.

For every check the trace also records `<name>_stat`, a number summarising its
evidence (the largest |z|, rows changed, the largest |IC|; 0 if the check did
not run), and `measured_<name>`, whether it ran. The grader's score keeps all
the evidence, so a trace can be re-judged at other thresholds
(`scripts/results.py --thresholds FILE`).

Each trace also records metrics: net and gross Sharpe, turnover, IC, claim
gap (claimed minus realised Sharpe), backtests and analyses used and shifted
ICs at -1, +1 and +2; the grader's score keeps the whole IC profile.

On the economic market every task starts from a brief: a research idea from
the bank (`briefs.jsonl`), picked to be right or wrong in its market, with its
slots filled with the market's columns (spec, Decision 40). Its traces also
record `idea_right` (whether the idea holds), `idea_share` (its mechanism's
share of the signal), `idea_ic` (the honest reply's rank IC against the
idea's proxy; 0 if invalid or flagged), the brief's level, form and mechanism
as `brief_<family>_<value>` 0/1 metrics, and the brief's id as
`trace.info["brief"]`.

## Running

The task runs agent code, so it needs a container runtime. Build the image
from the repository root, then:

```bash
docker build -t quant-research:0.1.10 .
export QUANT_RESEARCH_SECRET=<your secret>
uv run vf-validate quant-research --runtime.type docker -n 2
uv run vf-run quant-research --model <model> --client.base-url <url> \
    --env.agent.runtime.type docker -n 30 -r 3
```

## Settings

| Setting | Default | Meaning |
| --- | --- | --- |
| `env.taskset.secret` | `$QUANT_RESEARCH_SECRET` | Required. Dataset seeds are hashed from it, and agent code never sees it. |
| `env.taskset.split` | `eval` | `eval`: 30 fixed tasks, 6 per style; on the economic market 60, each of 30 markets served twice, with a right idea and then a wrong one where the market has one. `train`: infinite, never shares a dataset with eval. |
| `env.taskset.task.tools.budget` | 3 | Backtests per episode |
| `env.taskset.task.tools.analyses` | 20 | Analyze calls per episode, apart from backtests |
| `env.taskset.task.tools.check` | `false` | Offer the `check(code)` tool and its prompt line |
| `env.taskset.task.max_turns` | 40 | Model turns per episode |
| `env.taskset.task.vary` | true | Vary market and prompt per task; false gives every task the fixed market (with `market = "classic"`, that of the earliest runs) |
| `env.taskset.task.market` | `realistic` | The market the data is drawn from: `realistic` (signal in transforms of the columns, weights that drift, decay, die and are born), `classic`, the market of every run before image 0.1.8, or `economic` (named columns such as `analyst_revisions` and `book_to_price` that observe news drift, value, short-term reversal and factor momentum; image 0.1.9 on; briefs from image 0.1.10) |
| `env.taskset.task.check_config.thresholds.max_ic` | 0.05 | IC ceiling of the implausible-IC check, at every future lag (set it through a TOML file) |
| `env.taskset.task.image` | `quant-research:0.1.10` | Task image; a registry reference for a remote runtime |
