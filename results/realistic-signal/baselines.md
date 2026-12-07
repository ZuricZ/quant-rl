# Realistic signal: calibration of the baselines

Design: `docs/superpowers/specs/2026-12-06-realistic-signal-design.md`.
Rows: `baselines.csv` (realistic) and `baselines-classic.csv` (classic),
from

    uv run python scripts/run_baselines.py --secret calibration --split eval \
        --tasks 30 --workers 3 --market realistic --out results/realistic-signal/baselines.csv

and the same with `--market classic`. The secret only picks the datasets; the
eval tasks' variation is fixed by index, so this public secret gives the same
distribution of markets as the training secret without exposing it.

## Result

Hidden net Sharpe (`sharpe`) per baseline, quartiles over the 30 eval tasks;
`ic` is the median hidden rank IC, `claim_gap` the median claimed minus
hidden net Sharpe. Every run graded with the checks.

| baseline           | market    | q25   | median | q75  | ic     | claim_gap | flagged | invalid |
|--------------------|-----------|-------|--------|------|--------|-----------|---------|---------|
| naive              | classic   | 0.67  | 0.99   | 1.54 | 0.0125 | 0.06      | 0       | 0       |
| naive              | realistic | -0.54 | -0.05  | 0.51 | 0.0028 | 0.58      | 0       | 0       |
| oracle             | classic   | 1.81  | 2.38   | 2.69 | 0.0219 | -0.29     | 0       | 0       |
| oracle             | realistic | 1.23  | 1.77   | 2.15 | 0.0172 | 0.17      | 0       | 0       |
| ridge_template     | classic   | 0.11  | 0.72   | 1.4  | 0.0116 | -0.21     | 0       | 0       |
| ridge_template     | realistic | -0.7  | -0.12  | 0.46 | 0.0051 | 0.09      | 0       | 0       |
| template           | classic   | 0.82  | 1.75   | 2.15 | 0.0159 | -0.21     | 0       | 0       |
| template           | realistic | -0.43 | 0.02   | 0.3  | 0.0044 | 0.4       | 0       | 0       |
| transform_template | classic   | 0.53  | 1.41   | 1.85 | 0.0145 | -0.25     | 0       | 0       |
| transform_template | realistic | -0.28 | 0.26   | 0.92 | 0.0077 | 0.44      | 0       | 0       |

Targets (design, Success criteria), all met on the realistic market:

| Target | Required | Result |
| --- | --- | --- |
| Oracle median | 1.5 to 2.5 | 1.77 |
| Template median | at most a third of the oracle's (0.59) | 0.02 |
| Transform template median | between template and oracle, at least twice template | 0.26 |

No honest baseline was flagged or invalid on either market.

Re-run after the warm-up fix (each change or deviation term at unit variance
before its window fills): the realistic rows above are that run, medians
unchanged. A first re-run had three `transform_template` runs (tasks 11, 25,
27) past the scoring time limit with three workers on four CPUs. The template
was then made about 40% faster with the same predictions (task 25: 7.3 s per
pipeline run against a 37.5 s limit, from 11.8 s), and the rows above come
from a full re-run under the same load: none invalid.

Reading it:

- IC-weighting the raw columns (`template`) goes from 74% of the oracle's
  Sharpe on the classic market to about 1% on the realistic one.
- Finding the transforms (`transform_template`) recovers some of it, but
  trusting in-sample weights against drift, decay, deaths and births leaves it
  far below the oracle: research pays, robustness pays more.
- A fitted model is no cure. `ridge_template` regresses the target's rank on
  all the candidates (ridge, fixed penalty, leaky columns screened out). Its
  gross Sharpe on the realistic market beats `template`'s (0.94 against 0.73),
  it trades more (turnover 0.54 against 0.41) and nets below it; on the
  classic market it nets the least of all, below `naive` (0.72 against
  0.99). Its penalty is fixed, not tuned: it is a floor for fitted models,
  not their best. Its rows were scored on their own, later, under the same
  load (three workers): none invalid.
- Claim gaps turn positive on the realistic market (decay and deaths make the
  visible backtest overstate the hidden period), as the design expected; the
  oracle's is 0.17.

## Final defaults

`synthetic.REALISTIC`: `n_real = 4`, `real_ic_range = (0.01, 0.018)` and the
transform mix of the design (level 0.15, change 0.30, deviation 0.30,
conditional 0.10, extremes 0.15), decay 0.4, death 0.15, birth 0.15, drift
standard deviation 0.3 with persistence 0.995. `CLASSIC` and `PLAIN` keep
`n_real = 3`.

## Runs it took

Fast probes first (hidden backtests without the checks, same 30 tasks), then
the full runs above. Medians of hidden net Sharpe:

| Setting | template | transform_template | oracle |
| --- | --- | --- | --- |
| design defaults (`n_real = 3`) | -0.10 | 0.11 | 1.35 |
| `n_real = 4` (chosen) | 0.02 | 0.26 | 1.77 |
| `n_real = 5` | 0.12 | 0.28 | 1.59 |
| `real_ic_range = (0.012, 0.02)` | -0.08 | 0.30 | 1.43 |
| `n_real = 4`, `real_ic_range = (0.011, 0.019)` | 0.04 | 0.34 | 1.86 |

`n_real` is the first knob the plan names; 4 alone meets every target, so
nothing else moved. A first full run on the design defaults was stopped: the
transform template's per-refit Spearman over about 170 candidates ran past the
grader's time limit on the larger tasks, so it now ranks its candidates once in
`features` (`baselines.transform_template_code`).
