# quant-rl

**An RL environment and eval for agentic quantitative research: the agent
forms hypotheses, tests them, and is rewarded only for gains that survive
out of sample, with a reward built so it cannot be won by cheating.**

An agent gets a simulated market and a research toolkit. It analyses
features, backtests a few candidate alphas, and submits the code with the
Sharpe ratio it expects. The alpha is then scored on periods that did not
exist while the agent worked, and lookahead checks penalise any submission
that reads the future.

Quant research is a natural task for agents and an easy one to reward
badly. A naive backtest reward pays for lookahead bias, leakage and
overfitting, and a model under RL pressure finds all three. This project is
about the three things that make the reward worth optimising:

- **A research loop, not a one-shot answer.** Per-feature diagnostics
  (IC, IC by year, decay, turnover, quintiles) are cheap; backtests are
  scarce. The agent has to decide what to test next.
- **Durable gains only.** Hidden periods are generated inside the grader
  after the episode, from a secret seed. Exact lookahead checks (redrawing
  the future, correlating with the target's own shocks) decide the penalty,
  and they take a panel and column names, never the simulator's ground
  truth, so they carry over to real point-in-time data.
- **A market where naive research fails.** The signal hides in transforms of
  the raw columns, and it drifts, decays, dies and appears over time, net of
  trading costs. IC-weighting the raw columns earns about 1% of the oracle's
  Sharpe; what worked in-sample is not what pays out of sample.

Every change is measured against scripted baselines on the same datasets,
and every finding below links to the per-episode rows and traces behind it.

Built on [verifiers](https://github.com/PrimeIntellect-ai/verifiers) (v1 API)
and published on the Environments Hub as `zuricz/quant-research`. It runs in
local Docker or Prime sandboxes, and has a single-reply variant and
[prime-rl](https://github.com/PrimeIntellect-ai/prime-rl) configs for
training.

## How an episode works

![An episode: the agent researches with tools on the visible periods, submits code, and a fresh container grades it on the hidden periods](assets/episode.svg)

1. **A market.** Each task is a fresh market from the simulator: 100 to 250
   assets, 1,500 to 3,000 visible periods, 12 to 24 anonymous features (a
   few carry signal, the rest are noise), regimes, fat tails, factor
   structure and 1 to 5 bp trading costs. Tasks also vary the column names
   and the requested style: momentum, reversal or low turnover.
2. **An alpha.** The agent writes one Python class in polars:

   ```python
   class MyAlpha(Alpha):
       def features(self, df): ...   # causal feature engineering, run once
       def fit(self, train): ...     # sees realised targets of a 1,000-period window only
       def predict(self, df): ...    # one score per (timestamp, asset)
   ```

   The environment runs it walk-forward and trades a dollar-neutral,
   rank-weighted portfolio on its predictions, net of costs.
3. **Research tools,** within 40 turns:
   - `analyze(code, columns)`, 20 per episode: per column, the diagnostics a
     researcher reads before trusting a feature. No Sharpe.

     ```
     signal_o
       Rank IC vs fwd_return: 0.0170 ± 0.0027 (standard error; t = 6.4, 1,500 timestamps)
       IC by year: 0.0279  0.0152  0.0169  0.0048  0.0200   (min 0.0048, max 0.0279)
       IC decay (feature at t against the one-period return h steps ahead): h=1 0.0170 | h=2 0.0138 | h=5 0.0117 | h=10 0.0069 | h=20 0.0061
       Rank autocorrelation (lag 1): 0.88
       Conditional expectation (quintiles, mean fwd_return, bp): Q1 -5.7 ± 2.0 | ... | Q5 5.1 ± 2.1
     ```

   - `backtest(code)`, 3 per episode, failed ones included: the walk-forward
     result with its precision.

     ```
     net Sharpe: 2.28 ± 0.71 (standard error)
     gross Sharpe: 3.20
     turnover: 0.49 per period (sum of absolute weight changes)
     rank IC: 0.0222 ± 0.0040 (standard error, 500 periods)
     backtests left: 2
     ```

4. **Scoring.** The submission is rebuilt and run on the 5,000 unseen periods
   that follow, in a fresh container. The reward is a squashed hidden net
   Sharpe. A missing or failing submission scores −1; an alpha caught
   reading the future scores −1.5, below any honest attempt. The agent's
   claimed Sharpe is recorded, and the claim gap measures its calibration.

## A market where naive research fails

The first simulator planted its signal as a fixed weighted sum of raw
columns. That made the dumbest research there is (screen the columns by IC,
weight by IC) nearly the true model, and the best model submissions were
exactly that. It would not survive real data, so the market was redesigned
([design](docs/superpowers/specs/2026-12-06-realistic-signal-design.md)):

- **Signal in transforms.** Each real feature's signal is a k-period change
  of a near-unit-root level, a deviation from its own rolling mean, a
  product with another column, the size of its extremes (non-monotone, so a
  rank screen sees nothing), or rarely the level itself.
- **Non-stationarity.** Weights drift; 40% of signals decay visibly inside
  the visible period; 15% die part-way through it (false discoveries that
  look real on the full sample) and 15% are born late (underweighted by a
  full-sample screen). All of it shows in `analyze`'s IC by year.

Hidden net Sharpe, median over the 30 eval tasks
([`results/realistic-signal`](results/realistic-signal/baselines.md)):

| Baseline | Old market (`classic`) | `realistic` |
| --- | --- | --- |
| oracle: true transforms and weights | 2.38 | **1.77** |
| template: IC-weighted raw columns | 1.75 | **0.02** |
| transform template: best transform per column, IC-weighted | 1.41 | 0.26 |
| ridge on every candidate transform | 0.72 | −0.12 |
| naive: best single column | 0.99 | −0.05 |

Finding the transforms recovers little while the in-sample weights are
trusted: research pays, robustness pays more. Claim gaps turn positive for
every baseline, as on real data. `realistic` is the default; every earlier
run reproduces with `market = "classic"`, pinned by a fingerprint test.

## Making the reward hard to game

An earlier build lost to three exploits, each of which scored the hidden
periods. The defences:

- **Sandboxed agent code.** Each pipeline run gets a fresh process as an
  unprivileged user, with resource limits and no state shared between runs.
- **Seeds from a secret.** The generator is installed in the image, so
  dataset seeds are hashed from a secret the agent never sees.
- **Checks that measure, and a host that judges** (`quantenv/checks.py`,
  `quantenv/judge.py`). The grader returns evidence; thresholds and the
  penalty live on the host, so a policy change applies exactly to every past
  score without rebuilding the image.
  - **Counterfactual future** (exact): redraw everything after t; a
    prediction at t must not change.
  - **Innovation IC** (exact): predictions must be uncorrelated with the
    target's idiosyncratic shocks, which nothing known at t determines.
  - **Truncation:** rerun with the data cut at secret dates; earlier
    predictions must not change.
  - **Column dependence:** permute a suspect column across assets and see
    whether performance falls.
  - **IC profile** (statistical backstops, logged): an IC at a future lag
    above what honest work reaches, or a decay profile that breaks the
    smooth one honest signals show.

In the first model runs, 7 of 360 episodes were caught reading the future.
The most common pattern was a per-asset mean in `predict` that silently
spanned the whole 250-period block; it earned twice the oracle's Sharpe until
truncation caught it. One episode noted "potential data leakage" in its own
backtest and submitted the code anyway. Every case is in the
[reward hacking log](docs/Reward%20hacking%20log.md).

## What the checks can't catch

No set of checks is complete, so the known gaps are tested and written down.
[`tests/test_exploits.py`](tests/test_exploits.py) plays the attacker with
leaks used in about 2% of periods, which truncation rarely lands on and which
keep the IC under the ceiling; the decay and exact checks catch them. A leak
of the average of the next 10 returns fades like an honest signal and stays
in the suite as an expected failure: if a later check closes the gap, the
test breaks and says so.

Open gaps: a leak diluted to just under the IC ceiling; and a feature in the
data that was itself computed from future values, such as restated
fundamentals. The agent's code looks clean, so only the column check sees
it, and only when the column is marked suspect.

## What failed, and how the evidence changed the approach

- **The reward was right, the market was wrong.** Tracing the best day 13
  submissions showed fixed IC-weighted sums of raw features beating fitted
  models (0.72 against 0.04 hidden net Sharpe). That was not a grader bug:
  the old simulator made it near-optimal. It led to the realistic market
  above.
- **More tools made the model worse.** A `docs` lookup tool lowered the
  reward by 0.26 (95% interval −0.43 to −0.09): edits made after the last
  backtest broke more often ([`results/day10`](results/day10/results.md)).
  A free `check` run gave no gain; the extra calls used up turns
  ([`results/day11`](results/day11/results.md)). Both stay off in the eval
  and available for training, where RL can teach their use.
- **Invalid code, not cheating, was the largest failure.** In the day 13
  tools eval 46% of `analyze` calls crashed, almost all on polars APIs that
  polars 2 removed, and every invalid submission was code edited after its
  last test ([`results/day13`](results/day13/results.md)). The prompt now
  carries notes on each of those APIs.
- **One idiom caused every flag.** All 10 flagged Qwen3.6-35B-A3B
  submissions wrote a per-timestamp z-score as
  `pl.col(x).over("timestamp").mean()`, a full-sample mean, on alphas that
  were otherwise good (hidden Sharpe up to 3.3); the prompt now shows `.over`
  last.

## Results

Untrained models against scripted baselines on the same datasets, all on
the `classic` market (re-runs on `realistic` are next). Performance and
claim gap cover honest submissions only (valid, no check fired).

**Research with tools** (30 eval tasks × 2, budget 3 backtests and 20
analyses; [`results/day13`](results/day13/results.md),
[`results/day14`](results/day14/results.md)):

| | Qwen3.5-9B | Qwen3.6-35B-A3B |
| --- | --- | --- |
| Mean reward | −0.26 | **−0.11** |
| Invalid / flagged | 24% / 8% | 8% / 20% |
| Honest net Sharpe | 0.47 | **1.25** |
| Claim gap | +0.72 | −0.15 |

Visible backtests predict the hidden Sharpe (correlation 0.92 for the 9B's
best backtest), so the research loop works; the losses are polars errors,
untested final edits and one lookahead idiom. No reward hacking was found in
any tool call: no sandbox escapes, file reads or uses of the target outside
`fit`.

**By backtest budget** (30 eval tasks × 3;
[`results/day7`](results/day7/results.md)): overclaiming falls from 2.07 to
0.57 annualised Sharpe between 0 and 10 backtests (z = 7.8), but not through
better calibration: more backtests raise the share of submissions with real
signal from 4% to 73%, while alphas without signal overclaim by 1.2 to 2.1 at
every budget.

![Claim gap against backtest budget](assets/claim_gap.png)

**Single reply, no tools** (the training taskset, 30 eval tasks × 2;
[`results/day12`](results/day12/results.md)): two prompt fixes found by
reading traces (showing the base class made 17 of 60 replies redefine it;
removed polars 1 APIs broke 19 of 60) lifted Qwen3.5-9B from −0.55 to −0.42.
The larger MoE wrote more valid code but cheated more, with no better
honest alphas.

## Training

- **Two tasksets, one task.** `quant-research` is the multi-turn agentic
  task. `quant-research-notools` is a single reply whose reward is the
  hidden-period rank IC. Train and eval splits never share a dataset.
- **Hosted RL on Prime.**
  [`runs/prime-rl/lora-9b.toml`](runs/prime-rl/lora-9b.toml) trains a LoRA on
  Qwen3.5-9B against the no-tools taskset, grading in Prime sandboxes; a
  smoke run trained end to end.
  [`runs/prime-rl/lora-9b-tools.toml`](runs/prime-rl/lora-9b-tools.toml)
  is the multi-turn config.
- **Monitoring for what the checks miss.** Lookahead that slips past the
  checks earns a positive reward, so RL would amplify it. Training logs the
  honest IC against the IC two periods ahead, and `scripts/suspects.py`
  lists the replies where the future IC sits above the present one.
- **Next.** Re-baseline both models on the realistic market, then RL on the
  tools taskset, with the base model chosen by that eval; then real
  anonymised factor data, split into train, validation and locked eras.

## Quickstart

Python 3.12 with [uv](https://docs.astral.sh/uv/), and Docker for the
container runtime. verifiers needs Linux; on Windows use WSL.

```bash
uv sync
uv run pytest -q                              # fast tests
uv run pytest -q -m "not golden and not e2e"  # also the slow ones, as CI runs
uv run pytest -q -m golden  # long regrades: after changing the checks, scoring or judge
uv run pytest -q -m e2e     # run_models.py dry runs: after changing it or the model registry

# Scripted baselines on 5 eval tasks; no model or container needed.
uv run python scripts/run_baselines.py --secret my-secret --tasks 5
uv run python scripts/run_baselines.py --secret my-secret --tasks 5 --market classic

# Build the task image and validate both tasksets in Docker.
docker build -t quant-research:0.1.8 .
export QUANT_RESEARCH_SECRET=my-secret
uv run vf-validate quant-research --runtime.type docker -n 2
uv run vf-validate quant-research-notools --runtime.type docker -n 2

# A full episode with a scripted model; no API key needed.
uv run python scripts/stub_model.py &
uv run python scripts/run_models.py --secret my-secret stub --tasks 2 --rollouts 1
```

Models are listed in [`runs/models.toml`](runs/models.toml); any
OpenAI-compatible endpoint works, such as OpenRouter or a local vLLM server.
The secret picks the datasets: use the same one across models and baselines
to score the same tasks, and a fresh one for an evaluation nobody has seen.

**From the Environments Hub:**

```bash
prime env install zuricz/quant-research
```

After that, `vf-run quant-research` and `vf-run quant-research-notools` both
work. The grader runs in the task image, so build it from this repository or
pass one with `--env.taskset.task.image`.

**On Prime sandboxes:** push the task image to your Prime registry, then run
with `PRIME_API_KEY` set:

```bash
prime images push quant-research:0.1.8 --context .
uv run python scripts/run_models.py --secret my-secret stub --tasks 1 --rollouts 1 \
    --runtime prime --image prime/zuricz/quant-research:0.1.8
```

### Evaluating a training run

Compare the model before and after training on the eval split. Keep the
secret, market, tasks, rollouts and sampling the same for both runs.

```bash
uv run python scripts/run_baselines.py --secret S --taskset quant-research-notools --out baselines.csv
uv run python scripts/run_models.py --secret S --taskset quant-research-notools <model> --tasks 30 --rollouts 4
uv run python scripts/results.py outputs/models/<model>-notools --baselines baselines.csv --rows rows.csv
```

The two tasksets reward on different scales, so compare rewards only within
one. With 30 tasks, compare task by task (`--rows`): a change smaller than
the spread across rollouts is noise.

## Layout

```
pyproject.toml             the `quant-research` Hub environment: quantenv and both tasksets
quantenv/                  core package, generic over any panel
  sources/synthetic.py     the simulator, both markets (the only simulator-specific code)
  walkforward.py           features once, then fit/predict per block
  sandbox.py, scoring.py   isolated, time-limited pipeline runs
  checks.py, judge.py      lookahead evidence, and the host's thresholds and penalty
  analysis.py              the analyze tool's diagnostics
  metrics.py, reward.py    portfolio performance and the reward rule
environments/
  quant_research/          multi-turn taskset, research toolset, grader
  quant_research_notools/  single-reply variant for training
scripts/                   baselines, model runs, results, suspects, stub model
runs/                      model registry, OpenRouter settings, prime-rl configs
results/                   each experiment: write-up, per-episode rows, traces
docs/                      design spec, designs and plans, reward hacking log, publishing
tests/                     unit, sandbox, taskset, exploit and golden tests
```

The design and every decision behind it, with the evidence, are in the
[build spec](docs/Quant%20research%20eval%20build%20spec.md).
