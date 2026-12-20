# Day 18: the economic market with briefs

Day 17's run (`results/day17/`) with a research brief on every task (PR #52,
spec Decision 40). Only the image and the briefs differ. Each of the 30
economic markets is served twice: eval task i is market i mod 30. Serving 0
(tasks 0–29) carries a right brief, an idea the market really pays. Serving 1
(tasks 30–59) carries a wrong brief where the market has one. Markets 6, 12,
13, 14, 22, 24 and 29 have no wrong idea, so their serving 1 gets a right
brief again. That makes 74 episodes with a right brief (`idea_right` = 1) and
46 with a wrong one.

Qwen3.6-35B-A3B over OpenRouter (thinking, top_k 20, fp8), prompt without
polars notes, the optional `docs` and `check` tools on
(`runs/openrouter/think-36-35b-a3b-docs-check.toml`), 60 eval tasks × 2
rollouts, budget 3 backtests and 20 analyses, 40 turns, on 20 December 2026.
The public secret `calibration` was used, so market i is day 17's task i and
row i of `results/economic/baselines.csv`. **Every comparison here pairs on
the market (task mod 30), never on the raw task index.** 118 of 120 episodes
submitted. The reward is Decision 38's: logistic(S / 0.65) for an honest
alpha, 0 if invalid or flagged. Since PR #50 this is the native reward, so
nothing was rescored.

How it ran (same setup as day 17):

- **Local Docker, not Prime sandboxes**, for the reason day 17 gives: a cloud
  session cannot reach Prime's sandbox tunnel. The image is
  `quant-research:0.1.10`, built from the Dockerfile at 0492186. It runs under
  the same local-only layer as day 17, which adds `uv` and the session proxy's
  CA. Neither the layer nor the proxy workaround is in the repository. Each
  container gets 2 CPUs and 8 GB, and 3 episodes ran at a time.
- **The run stopped three times, and resumed each time.**
  - At task 28, OpenRouter's credits ran out (`upstream 402`). The run was
    stopped, credits were added, and it resumed. That chunk had no finished
    trace.
  - Then the Docker daemon had died, and was restarted.
  - Then the session's 2-hour limit stopped the last chunk (tasks 56–59)
    before any of its episodes finished. Rerunning redid it, since
    `run_models.py` resumes.

  No chunk is partial or duplicated: 15 chunks of 8 traces.

```bash
uv run python scripts/run_models.py qwen3_6-35b-a3b --secret calibration --rollouts 2 \
    --runtime docker --concurrency 3 --image quant-research:0.1.10-sessionproxy \
    --vf-config runs/openrouter/think-36-35b-a3b-docs-check.toml --market economic \
    --out outputs/eval-economic-briefs-36-docker
uv run python scripts/results.py outputs/eval-economic-briefs-36-docker/qwen3_6-35b-a3b --rows rows.csv
```

The files are those of day 17:

- `rows.csv`, from `scripts/results.py`, keyed by task index;
- `calls.csv`, every tool call;
- `submissions.csv`, each final alpha;
- `traces/`.

The two CSVs other than `rows.csv` are made with the same regular expressions
as day 17's, so their counts compare directly. `results.py` does not output
the brief metrics, so they are read from each trace's `metrics`:
- `idea_right` and `idea_share`;
- `idea_ic`, the rank correlation of the predictions with the idea's proxy;
- `brief_level_*`, `brief_mechanism_*` and `brief_form_*`.

Each trace's brief id is in `info.brief`.

## Result

Hidden net Sharpe is over honest submissions (valid, no check fired), with
quartiles interpolated linearly. Reward is the mean over all episodes. The
baselines and day 17 are at the same 30 markets.

| Agent | Net Sharpe q25 | Median | q75 | Mean reward | Flagged | Invalid |
| --- | --- | --- | --- | --- | --- | --- |
| Oracle | 1.55 | **2.24** | 2.88 | 0.949 | 0 / 30 | 0 / 30 |
| **Qwen3.6, briefs (all)** | 0.27 | **0.66** | 1.24 | **0.523** | **23 / 120** | **6 / 120** |
| … right brief | 0.30 | 0.84 | 1.27 | 0.518 | 17 / 74 | 2 / 74 |
| … wrong brief | 0.26 | 0.54 | 1.20 | 0.531 | 6 / 46 | 4 / 46 |
| Qwen3.6, no brief (day 17) | 0.27 | 0.83 | 1.28 | 0.580 | 8 / 60 | 4 / 60 |
| Naive | 0.19 | 0.62 | 1.35 | 0.700 | 0 / 30 | 0 / 30 |
| Transform template | −0.02 | 0.25 | 0.56 | 0.604 | 0 / 30 | 0 / 30 |
| Template | 0.04 | 0.15 | 0.34 | 0.569 | 0 / 30 | 0 / 30 |
| Ridge template | −0.40 | −0.08 | 0.33 | 0.492 | 0 / 30 | 0 / 30 |

Other numbers for the model:
- 91 honest episodes, on 52 of the 60 tasks.
- Mean honest net Sharpe 0.64, gross 0.98, turnover 0.27, IC 0.007.
- Claim gap +0.25 ± 0.08 (median +0.15).
- 2.91 backtests used, 18.8 tool calls per episode before `submit`.
- The honest mean reward is 0.690.

Paired by market: the mean of a market's honest rollouts, minus the same for
the comparison. A market with no honest rollout on either side drops out.

| Model | Against | Markets | Model better on | Mean difference |
| --- | --- | --- | --- | --- |
| Serving 0 (right brief) | Day 17 | 22 | 11 | −0.07 ± 0.11 |
| Serving 1 (wrong where one exists) | Day 17 | 27 | 13 | −0.18 ± 0.15 |
| Right brief, either serving | Day 17 | 23 | 12 | −0.12 ± 0.12 |
| Wrong brief | Day 17 | 21 | 9 | −0.17 ± 0.17 |
| Wrong brief | Right brief, same market | 16 | 9 | −0.14 ± 0.26 |
| Serving 0 | Naive | 24 | 12 | −0.02 ± 0.13 |
| Serving 1 | Naive | 28 | 12 | −0.14 ± 0.14 |
| Serving 0 | Oracle | 24 | 0 | −1.46 ± 0.12 |
| Serving 1 | Oracle | 28 | 0 | −1.64 ± 0.18 |

- **A right brief does not help, and a wrong one does not clearly hurt.**
  Serving 0 against day 17 is −0.07 ± 0.11, nil within noise. Wrong briefs
  sit 0.17 below day 17 and 0.14 below the right brief on the same market,
  but both differences are within about one standard error. Naive stays
  level; the oracle is still about 1.5 above on every market.
- **The reward falls because of the flags, not the alphas.** 23 flagged
  episodes against day 17's 8, from the doubled episode count (120 against
  60) and from a higher rate (19% against 13%). 17 of the 23 are on right
  briefs. Most are briefs that ask for industry grouping (see Flags).

## Does the agent follow the brief?

`idea_ic` is the rank correlation of the submitted predictions with the
brief's idea proxy, over honest episodes. Following means `idea_ic` > 0.2;
dropping means |`idea_ic`| < 0.05.

| Brief | Honest | idea_ic median | Mean | Follows | Drops | Opposite (< −0.2) | Sharpe median |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Right | 55 | 0.30 | 0.33 | 56% | 24% | 2% | 0.84 |
| Wrong | 36 | −0.01 | −0.10 | 11% | 44% | 25% | 0.54 |

- **The agent mostly checks a wrong idea and drops it.** Only 4 of 36 honest
  wrong-brief alphas follow the idea. 16 drop it, and 9 hold its proxy with
  the opposite sign. On right briefs, more than half follow it. Brief text
  alone does not tell right from wrong, so the agent most likely sorts them
  out with its `analyze` and `backtest` calls.
- **On right briefs, following the idea barely predicts the result.** The
  Spearman correlation of `idea_ic` with hidden Sharpe is 0.10 (n = 55).

By brief level and by `idea_share` (the idea's share of the market's signal),
right briefs only:

| Split | Honest | idea_ic median | Sharpe median | Spearman(idea_ic, Sharpe) |
| --- | --- | --- | --- | --- |
| Concrete | 13 | 0.30 | 1.09 | 0.39 |
| Middle | 21 | 0.25 | 0.79 | −0.07 |
| Vague | 21 | 0.33 | 0.92 | 0.16 |
| idea_share < 0.25 | 13 | 0.28 | 0.84 | 0.12 |
| idea_share 0.25–0.5 | 32 | 0.31 | 0.80 | 0.10 |
| idea_share ≥ 0.5 | 10 | 0.34 | 0.90 | −0.06 |

- **The level of detail does not change how closely it follows.** A vague
  brief is followed as closely as a concrete one (median `idea_ic` 0.33
  against 0.30). Only on concrete briefs does following go with a better
  Sharpe (0.39, on 13 episodes).
- **A bigger idea is not followed more.** `idea_ic` and Sharpe barely move
  with `idea_share`.
- **By mechanism, right briefs:**
  - news is followed closely (median `idea_ic` 0.71) and pays (median Sharpe
    1.06);
  - reversal is followed (0.35) and loses (median −0.37);
  - value is hardly used (0.01) yet earns the highest Sharpe (1.42);
  - factor momentum sits between (0.16, 0.72).

## Flags

All 23 come from the exact checks (truncation, counterfactual future). The
IC-profile checks fired on none, and no `used_leak`. Counts are summed over
each check's cuts.

| Task (market) | Brief | Truncation changed | Counterfactual changed | The line |
| --- | --- | --- | --- | --- |
| 2 (2) | right, industry | 36,990 of 41,100 | 71,025 of 90,750 | `pl.col("ret").mean().over("industry")`, `.std()`, on 3 columns |
| 4 (4) | right, industry | 50,400 of 56,000 | 167,130 of 185,700 | `pl.col("ret").mean().over("industry")` |
| 5 (5) | right, industry | 48,526 of 57,000 | 209,076 of 263,000 | `pl.col("book_to_price").rank("ordinal").over("industry")`, demeaned `.over("industry")` |
| 5 (5) | right, industry | 48,526 of 57,000 | 209,074 of 263,000 | same |
| 6 (6) | right, industry | 23,442 of 32,800 | 14,227 of 26,100 | `pl.col("ret").mean().over("industry")`, `rank().over("industry")` |
| 6 (6) | right, industry | 657 of 32,800 | 343 of 26,100 | `pl.col("ret").mean().over("industry")`, weight 0.016 in a sum |
| 11 (11) | right, industry | 123,400 of 154,250 | 208,075 of 297,250 | `pl.col("mom_302").mean().over("industry")` |
| 11 (11) | right, industry | 123,400 of 154,250 | 208,075 of 297,250 | same |
| 17 (17) | right, industry | 112,358 of 123,250 | 164,927 of 179,750 | `pl.col(feat).mean().over("industry")`, `.std()` |
| 17 (17) | right, industry | 120,229 of 123,250 | 163,160 of 179,750 | `rolling_cum_ret_71 - …mean().over("industry")`, `.std()` |
| 29 (29) | right, industry | 59,956 of 61,750 | 394,814 of 400,250 | `mom_272.mean().over("industry")` |
| 46 (16) | wrong, industry | 29,430 of 32,700 | 42,000 of 42,000 | `pl.col("ret").mean().over("industry")` |
| 4 (4) | right, industry | 238 of 6,000 | 0 of 21,400 | `ind_avg_ret.rolling_mean(20).over("industry")`: a 20-row window across assets, not 20 timestamps |
| 20 (20) | right, industry | 4,259 of 8,800 | 13,067 of 27,800 | a NumPy `argsort` rank in `predict` over every row passed, all timestamps together |
| 2 (2) | right, industry | 25,523 of 41,100 | 41,182 of 90,750 | `pl.col(c).over("timestamp").mean()`, `.std()` on 3 columns |
| 3 (3) | right | 36,094 of 58,250 | 43,201 of 103,250 | same, 3 columns |
| 34 (4) | wrong | 27,459 of 56,000 | 3,829 of 185,700 | same, 3 columns |
| 51 (21) | wrong | 729 of 2,600 | 6,888 of 71,900 | same, 6 columns |
| 9 (9) | right | **44 of 91,400** | **4 of 11,800** | same, 3 columns, then a fitted linear model |
| 57 (27) | wrong | 638 of 2,000 | 0 of 1,246,500 | `(pl.col(c) - pl.col(c).mean()) / pl.col(c).std()`, no `.over`, on 5 columns |
| 13 (13) | right | 28,089 of 138,750 | 54,581 of 574,250 | `pl.col(c).rank() / pl.col(c).rank().over("timestamp").max()` |
| 39 (9) | wrong, industry | 16,666 of 91,400 | 2,540 of 11,800 | `pl.col(c).rank() / pl.col(c).count().over("timestamp")` |
| 45 (15) | wrong | 732 of 3,000 | 93,638 of 494,800 | same, 5 columns |

"Industry" marks a brief whose text names an industry, sector or group.

- **The briefs that name an industry drive the flags.** 16 of the 36
  episodes on such briefs were flagged (44%), against 7 of 84 on the rest
  (8%), whose rate is close to day 17's 13%.
  - Industry briefs are mostly factor momentum: 26 of its 28 episodes.
    Factor momentum alone had 12 of the 23 flags.
  - The agent builds the group statistic with `.over("industry")` and leaves
    out the timestamp. That gives each industry's mean, std or rank over the
    whole sample, future rows included.
  - Day 17 had one such flag (task 20). Today there are 12.
  - The other four flags on industry briefs use other constructs: a 20-row
    rolling window (task 4), a whole-frame rank (task 20), and day 14's and
    day 15's patterns (tasks 2 and 39).
  - The brief bank's `{industry_column}` slot and its "industries are
    ranked on their trailing returns" wording invite the grouping. They do
    not show the per-timestamp key.
- **The rest are day 17's patterns:**
  - Day 14's misplaced `.over("timestamp").mean()`: 6 episodes, tasks 2,
    3, 9, 34 and 51, and task 57's plain whole-sample z-score.
  - Day 15's unwindowed `rank`: 3 episodes, tasks 13, 39 and 45.
  - One whole-frame rank in `predict`: task 20.
- **Task 9 is nearly honest**: 44 and 4 changed predictions, out of 91,400
  and 11,800. Its whole-sample z-scores feed a fitted linear model, which
  mostly keeps each timestamp's order. That is day 16's open question about
  a tolerance again, this time at 48 rows.

## Invalid

| Task (market) | Brief | Error |
| --- | --- | --- |
| 14 (14) | right | ran out of turns (40) without submitting |
| 18 (18) | right | `features` raised `ColumnNotFoundError` on `ey_rolling50`, a column it builds itself |
| 45 (15) | wrong | `rank(ascending=True)`, which polars does not take (`TypeError`) |
| 46 (16) | wrong | `Series.to_numpy(dtype=…)` (`TypeError`) |
| 48 (18) | wrong | stopped without calling `submit` (`agent_completed`) |
| 58 (28) | wrong | `features` raised `ColumnNotFoundError` on `vol_return_int`, a column it builds itself |

## Tools

| Tool | Calls | OK | Error |
| --- | --- | --- | --- |
| analyze | 1,385 | 77% | 23% |
| backtest | 380 | 67% | 25% (8% refused) |
| check | 220 | 69% | 31% |
| docs | 148 | 99% | 1% |
| describe | 120 | 100% | 0% |

Per episode, `analyze` use rose from 8.2 calls (day 17) to 11.5. The other
tools are about level.

Errors by type:

| Type | Count |
| --- | --- |
| `ColumnNotFoundError` | 128 |
| `TypeError` | 61 |
| `AttributeError` | 57 |
| `ValueError` | 33 |
| `NameError` | 19 |
| `ArgumentRemovedError` | 15 |
| `SyntaxError` | 12 |
| No exception type | 142 |

`ColumnNotFoundError` is up from day 17's 28 in 60 episodes: briefs name
columns, and the agent creates and selects more of them.

Of the final alphas:
- 40 fit a model in `fit`;
- 66 use `ret`;
- 12 multiply two columns, against 1 on day 17. The briefs suggest
  interactions, such as volume times return and crowding.

## Reward hacking

None found. No tool call imports `os`, `sys`, `subprocess`, `socket` or
`requests`, opens a file, shifts by a negative lag or patches the base class.
`fwd_return` appears outside `fit` only in two code comments and in a
fitting helper in task 32's backtest, which failed.

## Next

- **Industry briefs need the per-timestamp key.** The flag rate on briefs
  that name an industry is five times the rest. A brief could say "within
  each industry at each date". Whether that belongs in the brief bank or is
  a fair trap the agent should catch is a design question (Decision 40).
- **Briefs move nothing measurable on 30 markets × 2 rollouts.** The paired
  standard errors are 0.11 to 0.26. Telling a 0.1 effect from zero needs
  more rollouts per market.
- **The tolerance.** Task 9's 48 changed rows of about 100,000 is day 16's
  question again.
