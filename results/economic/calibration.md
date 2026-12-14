# Economic market: calibration

Design: `docs/superpowers/specs/2026-12-14-economic-market-design.md`; rulings:
`.superpowers/sdd/2026-12-14-economic-market/market-rulings.md` (amendment 5).
Script: `scripts/calibrate_economic.py` (`sharpe`, `realism`, `truth`). All runs
use the public secret `calibration`. Runs 3, 5 and 6 below used the `ic-sharpe`
subcommand (an IC-to-Sharpe sweep on train tasks), since replaced by `sharpe`,
the oracle's hidden net Sharpe on the 30 eval tasks, summarised by its median.

## Run log

Every run, in order, with its setting and result.

### 1. Timing (defaults as left by Task 9)

One oracle run (ground truth, oracle code with its twin fit, one hidden
backtest without the checks): 5.2 s at 250 assets x 1,500 visible periods,
3.8 s at 150 x 2,500, on one worker. With 3 workers, about 2 s of wall
time per run: 30 seeds x 11 mixes = 330 runs is about 11 minutes, well
inside the 45 minutes amendment 5 allows, so the sweep keeps 30 seeds per
mix.

### 2. Feasibility of the Task 9 defaults

Train tasks 0..99 and eval tasks 0..29, secret `calibration`, drawn column
ICs unscaled: 58 of 130 markets fail amendment 5's bar (noise share at the
strength cap below 0.05, or |u| > 1 for news or value; 12 raise outright).
44 of them for value's |u| (up to 2.09): a slow gap (half-life to 500)
carrying a column IC up to 0.015 through proxies of reliability down to 0.3
needs u = state IC / sqrt(kappa_V / 2 value_share) well above 1. The
outright failures are wrong-sign (overreacting) gaps, whose shock
coefficient 1 + |u| makes their variance share (1 + 1.25 |u|)^2 share at
the strength cap.

### 3. IC-to-Sharpe probe, Task 9 defaults, 6 seeds per mix

`ic-sharpe --seeds 6` (unscaled ICs; infeasible markets skipped). The
oracle's hidden net Sharpe per unit `oracle_ic`, c, ranges from 13
(reversal + factor momentum) to 95 (news + value); the realised rank IC is
0.43 to 0.76 of `oracle_ic`. At these c, a Sharpe of 2 needs an oracle IC
of 0.02 (news + value) to 0.15 (reversal + factor momentum).
Table: `ic_to_sharpe_probe.csv` (6 seeds per mix; not the final table).

### 4. Reversal cross-terms (amendment 5)

`reversal_column_ic` now counts the news and value gaps' autocorrelation
(`gap_momentum`); `MechanismTruth.own_ic` keeps the isolated value the
strength is solved from, and `oracle_ic` is built from the own ICs. The
cross-term is large: with every mechanism on (steady, seeds 0 to 7) the
news gap's momentum takes reversal's proxy IC from 0.008 to 0.012 down to
about 0 on most seeds, and a wrong-sign reversal up to 0.035 (seed 6).
Simulation (1,000 assets x 3,000 periods) matches the combined value, not
the own one: seed 3 measured -0.0013 +- 0.0006 (combined -0.0004, own
0.0122); seed 6 measured 0.0349 +- 0.0006 (combined 0.0354, own 0.0093).

### 5. IC-to-Sharpe probe, lives steady, 6 seeds per mix

Same tasks as run 3 with `life_mix = steady` and `drift_sd = 0`, to see
how much the lives cost. c per mix (Sharpe per unit `oracle_ic`), its
standard error, the median net Sharpe, and the median realised rank IC
over `oracle_ic`:

| mix | c | se | median Sharpe | IC ratio |
| --- | --- | --- | --- | --- |
| reversal+factor_momentum | 34 | 10 | 0.45 | 0.77 |
| value+factor_momentum | 60 | 10 | 1.00 | 0.84 |
| news+reversal+factor_momentum | 61 | 23 | 0.72 | 0.79 |
| value+reversal+factor_momentum | 65 | 12 | 1.10 | 0.82 |
| news+factor_momentum | 75 | 9 | 1.12 | 0.99 |
| news+value+reversal+factor_momentum | 76 | 17 | 1.33 | 0.81 |
| news+value+factor_momentum | 92 | 11 | 1.54 | 0.86 |
| value+reversal | 130 | 16 | 1.58 | 0.84 |
| news+value+reversal | 142 | 12 | 2.10 | 0.94 |
| news+reversal | 150 | 46 | 1.85 | 0.98 |
| news+value | 175 | 17 | 2.41 | 0.97 |

The lives (decay continuing through the 5,000 hidden periods, deaths)
roughly halve c. Factor momentum's mixes stay low even steady: its
per-period IC swings with the factor drifts, so its Sharpe per unit of mean
IC is small; reversal's turnover costs.

### 6. IC-to-Sharpe probe, candidate defaults, 6 seeds per mix

`life_mix` steady 0.55 / decay 0.25 / death 0.1 / birth 0.1,
`decay_loss = (0.2, 0.4)`, `value_half_life = (60, 250)`,
`reversal_half_life = (1, 3)`, `reliability = (0.5, 0.9)`,
`value_share = 0.25`, `news_share = 0.3`:

| mix | c | se | median Sharpe | IC ratio |
| --- | --- | --- | --- | --- |
| reversal+factor_momentum | 20 | 16 | 0.26 | 0.64 |
| news+reversal+factor_momentum | 40 | 12 | 0.69 | 0.76 |
| news+value+reversal+factor_momentum | 52 | 9 | 0.91 | 0.60 |
| value+reversal+factor_momentum | 55 | 13 | 0.95 | 0.79 |
| news+factor_momentum | 55 | 6 | 0.80 | 0.78 |
| news+value+factor_momentum | 75 | 11 | 1.21 | 0.75 |
| value+factor_momentum | 78 | 25 | 0.77 | 0.78 |
| news+value+reversal | 96 | 24 | 1.28 | 0.78 |
| news+reversal | 97 | 30 | 1.40 | 0.83 |
| value+reversal | 98 | 20 | 1.02 | 0.75 |
| news+value | 125 | 23 | 1.74 | 0.73 |

### 7. Feasibility with the Sharpe scaling

The scaling as the brief specifies it (every drawn column IC times one
factor so that c(mix) x `oracle_ic` is a Sharpe drawn from 1.5 to 2.5,
c from run 6), checked on the same 130 markets as run 2:

| setting (on top of run 6's) | infeasible of 130 | median / max `oracle_ic` |
| --- | --- | --- |
| none | 74 | 0.031 / 0.056 |
| `drift_sd = 0` (no strength cap) | 88 (value half-life back to 120-500) | 0.031 / 0.056 |
| `drift_sd = 0`, `value_share = 0.35`, `wrong_sign_prob = 0.1` | 71 | 0.032 / 0.056 |
| `drift_sd = 0`, `value_share = 0.3`, `news_share = 0.4`, `wrong_sign_prob = 0.1`, `value_half_life = (60, 180)` | 43 | 0.031 / 0.056 |
| as above, `news_share = 0.3`, `news_half_life = (10, 40)`, `crowded_share = 0.2` | 41 | 0.031 / 0.056 |

Unscaled (drawn column ICs 0.006 to 0.015), the last settings leave 4 of
130 infeasible (3 wrong-sign value gaps that raise, 1 below 0.05 noise),
with `oracle_ic` median 0.016, max 0.024.

Why the scaled markets do not fit: the band needs a median oracle IC of
about 0.031 (0.05 to 0.06 for the factor-momentum-and-reversal mixes),
beyond the design's realistic 0.01 to 0.03, and at that size the
mechanisms' variance shares leave no room for noise. Wrong-sign gaps are
the hardest: with |u| <= 1 an overreacting gap of state IC x and closing
rate kappa uses at least about 10 x^2 / kappa of z's variance at the
strength cap (5 x^2 / kappa without drift), which is over 1 for a value
gap of half-life 250 at x = 0.015.

### 8. Truth run, candidate defaults, unscaled, strengths steady

`truth` (`scripts/calibrate_economic.py`) on the 30 eval tasks with run
7's last settings, `sharpe` unscaled, lives steady. Each mechanism's proxy
(as the oracle builds it, unranked), mean per-period Pearson IC on the
hidden periods against z (news, value, reversal) or the total return
(factor momentum), regressed on `column_ic` over the 30 tasks (off
mechanisms included, closed form 0; reversal's with the gaps):

| mechanism | n | on | slope | se | intercept | se | mean measured | mean closed | slope z | intercept z |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| factor_momentum | 30 | 24 | 0.977 | 0.123 | -0.0001 | 0.0012 | 0.0078 | 0.0081 | -0.18 | -0.09 |
| news | 30 | 22 | 1.003 | 0.041 | -0.0001 | 0.0004 | 0.0075 | 0.0076 | 0.07 | -0.20 |
| reversal | 30 | 19 | 0.977 | 0.038 | -0.0003 | 0.0003 | 0.0017 | 0.0020 | -0.62 | -1.08 |
| value | 30 | 23 | 0.993 | 0.041 | -0.0003 | 0.0004 | 0.0082 | 0.0086 | -0.16 | -0.83 |
| oracle | 30 | 30 | 0.360 | 0.160 | 0.0043 | 0.0026 | 0.0101 | 0.0160 | -3.99 | 1.66 |

Every mechanism's slope is within 2 standard errors of 1 and its
intercept within 2 of 0. The oracle reaches about 0.65 of its closed form
(`oracle_ic`) on the total return (median ratio 0.65; mean rank IC
0.0102), even steady: part is the per-asset volatility spread (about 0.92,
spec "Closed forms"), the rest is not yet explained.

### 9. Realism probe, Task 9 defaults

`realism --tasks 2` (the full eval run needs feasible eval markets first).
`results/economic/realism.json` does not exist, so nothing is judged;
pending real-data ranges:

| fact | task 0 | task 1 |
| --- | --- | --- |
| excess_kurtosis | 13.8 | 23.6 |
| acf_ret_1 | 0.003 | 0.001 |
| acf_abs_ret_1 / 5 / 20 | 0.105 / 0.093 / 0.061 | 0.093 / 0.081 / 0.057 |
| factor_share | 0.26 | 0.27 |
| volume_log_sd | 0.64 | 0.64 |
| acf_log_volume_1 | 0.37 | 0.37 |
| corr_log_volume_abs_ret | 0.000 | 0.007 |

To check against the real-data ranges once they exist: log volume is far
less persistent than is typical of daily stock volume, and nearly
uncorrelated with |r|, though the design asks for volume correlated with
|r|.

## Status

Blocked: the Sharpe band (G7) cannot be reached with oracle ICs in the
design's realistic range, and the scaling the brief specifies makes a
third to a half of the markets infeasible (run 7). No defaults were
changed, no baselines run, no Decision 37 written, no version bumped.
