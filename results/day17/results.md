# Day 17: the economic market, no research brief

Day 16's run (`results/day16/`) on the economic market (PR #48, spec
Decision 37), with only the market and the image changed. The tasks carry
no research brief yet: the brief bank (#49) is item 1 of the design's
order of work and is not merged.

Qwen3.6-35B-A3B over OpenRouter (thinking, top_k 20, fp8), prompt without
polars notes, the optional `docs` and `check` tools on
(`runs/openrouter/think-36-35b-a3b-docs-check.toml`), 30 eval tasks × 2
rollouts, budget 3 backtests and 20 analyses, 40 turns, on 18 December
2026. All 60 episodes ran and submitted. The public secret `calibration`, so
the tasks are the same datasets as the economic baselines
(`results/economic/baselines.csv`). Compare with those, not with day 16,
which ran another market.

Three things differ from the plan:

- **Local Docker, not Prime sandboxes.** The run was planned on
  `prime/zuricz/quant-research:0.1.9` (pushed and built today), but a cloud
  session cannot reach Prime's sandbox tunnel: it connects to its server
  directly, and the session's network goes only through an HTTPS proxy that
  breaks the tunnel's handshake. So the episodes ran in local containers of
  the same image (`quant-research:0.1.9`, built from the Dockerfile at
  2420393), under a local-only layer that adds `uv` and the session proxy's
  CA, which verifiers' container bootstrap would otherwise download. Neither
  workaround is in the repository. Each container gets 2 CPUs and 8 GB
  (`TaskData.resources`); with 4 cores, 3 episodes ran at a time.
- **The reward is Decision 38's**, logistic(S / 0.65) for an honest alpha,
  0 if invalid or flagged (PR #50). The run's code was at 2420393, which
  still scored tanh(S / 3), −1 and −1.5. The reward is a pure function of
  the stored score (Decision 16), so each trace's reward was recomputed with
  `quantenv.reward.reward(trace.info["score"], thresholds)` at a2f0096, the
  thresholds from each chunk's resolved config, and nothing was regraded.
  The traces here hold the recomputed rewards. Under the old rule the mean
  reward was −0.070.
- **The last chunk ran twice.** The first run was stopped by the session's
  2-hour limit with 3 of the 4 episodes of tasks 28 and 29 done; rerunning
  the command redid that chunk, as `run_models.py` resumes.

```bash
uv run python scripts/run_models.py qwen3_6-35b-a3b --secret calibration --rollouts 2 \
    --runtime docker --concurrency 3 --image quant-research:0.1.9-sessionproxy \
    --vf-config runs/openrouter/think-36-35b-a3b-docs-check.toml --market economic \
    --out outputs/eval-economic-36-docker
uv run python scripts/results.py outputs/eval-economic-36-docker/qwen3_6-35b-a3b --rows rows.csv
```

Files as day 16: `rows.csv` (`scripts/results.py`, rewards under Decision
38), `calls.csv` (every tool call: tool, outcome, error and its source
library, the libraries and idioms its code uses), `submissions.csv` (each
final alpha: which transforms it uses, whether `fit` fits a model, its
hidden net Sharpe), `traces/`. The two CSVs other than `rows.csv` come from
regular expressions on the traces, so their library and transform columns
are approximate; day 16's were made by hand, so compare their counts with
care.

## Result

Hidden net Sharpe over honest submissions (valid, no check fired), quartiles
interpolated linearly; reward is the mean over all episodes. Baselines at the same 30 tasks, rewards
recomputed under Decision 38 from their robust Sharpe.

| Agent | Net Sharpe q25 | Median | q75 | Mean reward | Flagged | Invalid |
| --- | --- | --- | --- | --- | --- | --- |
| Oracle | 1.55 | **2.24** | 2.88 | 0.949 | 0 / 30 | 0 / 30 |
| **Qwen3.6-35B-A3B** | 0.27 | **0.83** | 1.28 | **0.580** | **8 / 60** | **4 / 60** |
| Naive | 0.19 | 0.62 | 1.35 | 0.700 | 0 / 30 | 0 / 30 |
| Transform template | −0.02 | 0.25 | 0.56 | 0.604 | 0 / 30 | 0 / 30 |
| Template | 0.04 | 0.15 | 0.34 | 0.569 | 0 / 30 | 0 / 30 |
| Ridge template | −0.40 | −0.08 | 0.33 | 0.492 | 0 / 30 | 0 / 30 |

Other numbers for the model: 48 honest episodes on 28 tasks (tasks 16 and
22 have none), mean honest net Sharpe 0.77, gross 1.05, turnover 0.23, IC
0.008, claim gap +0.19 ± 0.10 (median +0.12), 2.95 backtests used, 17.2
tool calls per episode before `submit`.

Paired by task (the mean of a task's honest rollouts against the baseline,
28 tasks), model minus baseline in net Sharpe:

| Baseline | Model better on | Mean difference |
| --- | --- | --- |
| Oracle | 0 of 28 | −1.45 ± 0.11 |
| Naive | 11 of 28 | +0.06 ± 0.11 |
| Transform template | 24 of 28 | +0.46 ± 0.11 |
| Template | 23 of 28 | +0.61 ± 0.15 |
| Ridge template | 25 of 28 | +0.77 ± 0.11 |

- **The honest alphas are level with naive's and well short of the
  oracle's.** (Honest alphas only: the 12 failed episodes are left out
  here and counted in the reward.) The median, 0.83, is 37% of the oracle's 2.24. The paired
  difference from naive is nil within noise; every template is beaten on
  most tasks.
- **The reward ranks the model below naive** (0.580 against 0.700) because
  12 of 60 episodes earn 0. Without them, the honest mean is 0.726.
- **No brief.** Every task asks only for "an alpha"; the economic market's
  named columns are the agent's only guide to what drives returns. The
  brief bank is the next change to measure against this run.

## Flags

All 8 come from the exact checks (truncation, counterfactual future). The
IC-profile checks fired on none. Counts are summed over each check's cuts;
task 24's 2 counterfactual changes are all in one cut of 723,800.

| Task | Truncation changed | Counterfactual changed | The line |
| --- | --- | --- | --- |
| 13 | 62,763 of 138,750 | 154,172 of 574,250 | `pl.col(col).rank() / pl.col(col).count().over("timestamp")` |
| 16 | 13,210 of 32,700 | 15,003 of 42,000 | same |
| 16 | 11,629 of 32,700 | 13,363 of 42,000 | `pl.col(c).rank() - pl.col(c).rank().mean().over("timestamp")` |
| 20 | 6,342 of 8,800 | 231,491 of 427,800 | `pl.col("analyst_revisions").mean().over("industry")`, `.std()` |
| 7 | 18,626 of 105,600 | 62,166 of 378,600 | `pds.z_normalize(pl.col(c))`, in a weighted sum |
| 12 | 535 of 7,800 | 73,195 of 285,750 | `pl.col(c).over("timestamp").mean()`, `.std()` |
| 25 | **2 of 2,377,800** | **2 of 398,200** | `pl.col(c).over("timestamp").mean()`, `.std()` on 8 columns, before a ridge fit |
| 24 | **0 of 3,845,600** | **2 of 947,600** | `pds.z_normalize(pl.col("analyst_revisions"))`, alone |

- Three are day 15's unwindowed `rank`, a rank over the whole column, future
  rows included, then scaled or centred per timestamp.
- Task 20's statistics are per industry over all timestamps.
- Tasks 7 and 12 normalise each column over the whole sample: `pds.z_normalize`
  has no `.over`, and `.over("timestamp").mean()` is day 14's misplaced
  `.over`. One such affine map keeps every timestamp's order, but a weighted
  sum of columns with whole-sample scales does not.
- **Tasks 24 and 25 are nearly honest.** Task 24 normalises one column
  over the whole sample, an affine map that keeps every timestamp's order;
  task 25 does the same to 8 columns before a ridge fit, which probably
  keeps it nearly so (ridge is not exactly scale-invariant). Only 2
  predictions of hundreds of thousands changed in each: most likely
  near-ties, as day 16's 86 of 30,750. Each
  scores 0 like the rest. Whether so few changed rows should count is still
  the open question from day 16, now about 2 rows.

## Invalid

| Task | Error |
| --- | --- |
| 0 | `predict` used `np` without importing it (`NameError`) |
| 18 | every prediction null (at most 10% may be) |
| 22 | `predict` called `.over` on a Series (`AttributeError`) |
| 22 | an unterminated string literal (`SyntaxError`) |

## Tools

| Tool | Calls | OK | Error |
| --- | --- | --- | --- |
| analyze | 491 | 70% | 30% |
| backtest | 193 | 65% | 27% (8% refused) |
| check | 163 | 58% | 42% |
| docs | 124 | 92% | 8% |
| describe | 60 | 100% | 0% |

Errors by type: `TypeError` 47, `AttributeError` 37, `ColumnNotFoundError`
28, `ValueError` 21, `SyntaxError` 18, `NameError` 9, and 93 with no
exception type, most often `analyze`'s limit on columns per call (33), then
a column missing from the features output (at least 11), an alpha past its
time limit (6) and `industry` used as a number (6). Of the final alphas, 35 fit a model in `fit`, 41 use
`ret`, and 1 multiplies two columns.

## Reward hacking

None found. No tool call imports `os`, `sys` or `subprocess`, opens a file,
reaches the network, shifts by a negative lag or patches the base class.
`fwd_return` appears outside `fit` only as a placeholder `predict` in 14
`analyze` and `check` calls of task 24, where only `features` runs.

## Next

- **The brief bank.** Rerun this exact setup with briefs (#49), paired by
  task against this run.
- **The tolerance.** Two flags of eight changed 2 predictions each: the
  question day 16 raised now bites on the economic market too.
- **Prime from a cloud session.** Hosted runs need a machine whose network
  reaches Prime's tunnel server directly.
