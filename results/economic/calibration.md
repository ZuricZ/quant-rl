# Economic market: calibration

Design: `docs/superpowers/specs/2026-12-14-economic-market-design.md`; rulings:
`.superpowers/sdd/2026-12-14-economic-market/market-rulings.md` (amendment 6,
which sets the final defaults; amendment 5 for the runs before it).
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

Status after run 9 (Task 10, superseded by amendment 6 and runs 10 to
14): the Sharpe band (G7) could not be reached with oracle ICs in the
design's realistic range, and the scaling the brief specified made a third
to a half of the markets infeasible (run 7). Calibration stopped there,
with no defaults changed, until the owner chose option 2 of the diagnosis.

### 10. Option 2 (owner's choice; rulings, amendment 6)

The diagnosis (`.superpowers/sdd/2026-12-14-economic-market/diagnosis.md`)
found run 8's 0.65 to be a bug in `truth_run` (weights fitted on ranked
proxies applied to unranked ones), and Sharpe per unit IC low for three
reasons: IC weights that overweight factor momentum (per-period IC
standard deviation 0.23 against 0.07), reversal's turnover, and decays that
went on to 0 through the hidden period. The owner chose its option 2, built
in commits af315c1 and 06c39bc:

- oracle weights w = Sigma_IC^-1 mu_IC from the proxies' per-period ICs on
  the twin, and an EMA of the prediction with alpha in (1, .5, .3, .2)
  chosen on the twin; `oracle_ic` from the active column ICs and with
  E sigma / sqrt(E sigma^2);
- decays level off, m(t) = 1 - L (1 - exp(-3 t / n_visible)), L in
  (0.2, 0.4); `life_mix` steady .55 / decay .25 / death .1 / birth .1;
  `drift_sd` 0;
- G7 a median: no per-task Sharpe scaling, no IC-to-Sharpe table (the
  `ic-sharpe` subcommand is replaced by `sharpe`);
- value never wrong-signed; wrong-sign news half-life (10, 30);
  `wrong_sign_prob` 0.1; an event news column only with
  `analyst_revisions`;
- `news_share` 0.2, `value_share` 0.3, `news_half_life` (40, 120),
  `value_half_life` (60, 150), `reversal_half_life` (2, 5), `reliability`
  (0.5, 0.9), `crowded_share` 0.2; column ICs news, value and factor
  momentum (0.010, 0.016), reversal (0.010, 0.018);
- size loading 0.3 times the standardised log cap (variance 0.09);
- reversal's strength solved from its combined column IC (with the gaps'
  cross-terms), so its `column_ic` is the draw;
- volume: log V = base + log A + 0.5 AR(0.98) + 0.2 |r|std + 0.5 log v +
  0.2 |xi|std.

Feasibility, re-checked in Task 10b (`ground_truth` of eval tasks 0..29
and train tasks 0..399 at `calibration`, every task shape): **0 of 430
infeasible**; the least noise share at the strength cap is 0.106, the
largest |u| of news or value 0.783.

### 11. Oracle Sharpe, final defaults

`sharpe --tasks 30 --secret calibration --workers 3` (about 130 s), the
oracle's hidden net Sharpe without the checks, lives as drawn. Quantiles
are linearly interpolated: the subcommand used polars' default, the
nearest value, which printed a median of 2.39 and IQR [1.87, 3.05] for the
same 30 Sharpes (Task 10a's report quotes those); it now interpolates, as
a median does. Rerun after the sign fix (below), with identical per-task
results:

| | q25 | median | q75 |
| --- | --- | --- | --- |
| net Sharpe | 1.88 | **2.38** | 3.02 |
| `oracle_ic` | 0.0167 | 0.0189 | 0.0209 |
| realised rank IC | 0.0123 | 0.0134 | 0.0148 |

The median is inside G7's 1.5 to 2.5. Min 1.02 (task 23, reversal +
factor momentum), max 3.85 (task 29, all four); 25 of 30 tasks at 1.5 or
above, 12 inside the band. Median turnover 0.074; realised rank IC over
`oracle_ic` median 0.73. By mix, median net Sharpe: with factor momentum
and reversal 1.87 (15 tasks), factor momentum without reversal 2.39 (9),
reversal without factor momentum 2.73 (4), neither 2.69 (2). Per task:

| task | mix | N | visible | cost bp | `oracle_ic` | rank IC | gross | net | turnover |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | news+fm | 250 | 1500 | 2.2 | 0.0186 | 0.0115 | 2.53 | 2.36 | 0.066 |
| 1 | value+rev | 150 | 2500 | 2.1 | 0.0167 | 0.0154 | 2.74 | 2.39 | 0.196 |
| 2 | news+fm | 150 | 2500 | 2.8 | 0.0159 | 0.0127 | 2.02 | 1.91 | 0.056 |
| 3 | news+value+fm | 250 | 3000 | 1.2 | 0.0209 | 0.0122 | 2.45 | 2.39 | 0.051 |
| 4 | news+rev+fm | 100 | 3000 | 1.1 | 0.0190 | 0.0132 | 1.41 | 1.36 | 0.096 |
| 5 | value+rev+fm | 200 | 2000 | 2.7 | 0.0220 | 0.0187 | 3.78 | 3.10 | 0.250 |
| 6 | all four | 100 | 2000 | 2.5 | 0.0217 | 0.0141 | 1.95 | 1.64 | 0.209 |
| 7 | value+fm | 200 | 2500 | 2.7 | 0.0186 | 0.0139 | 3.03 | 2.85 | 0.061 |
| 8 | all four | 100 | 2500 | 2.5 | 0.0208 | 0.0141 | 1.98 | 1.87 | 0.076 |
| 9 | news+value | 200 | 2000 | 2.9 | 0.0154 | 0.0118 | 2.46 | 2.33 | 0.047 |
| 10 | news+rev+fm | 150 | 3000 | 2.8 | 0.0214 | 0.0126 | 2.05 | 1.46 | 0.274 |
| 11 | value+rev+fm | 250 | 3000 | 1.7 | 0.0192 | 0.0140 | 3.70 | 3.47 | 0.107 |
| 12 | all four | 150 | 1500 | 1.3 | 0.0188 | 0.0137 | 2.42 | 2.31 | 0.097 |
| 13 | all four | 250 | 2500 | 1.1 | 0.0211 | 0.0141 | 3.31 | 3.27 | 0.037 |
| 14 | all four | 200 | 2000 | 2.7 | 0.0220 | 0.0149 | 3.12 | 2.73 | 0.144 |
| 15 | value+rev | 200 | 2000 | 1.5 | 0.0157 | 0.0129 | 3.19 | 3.07 | 0.072 |
| 16 | news+value+rev | 100 | 1500 | 1.7 | 0.0185 | 0.0164 | 2.56 | 2.20 | 0.272 |
| 17 | news+value+fm | 250 | 2000 | 2.6 | 0.0201 | 0.0125 | 3.04 | 2.92 | 0.044 |
| 18 | value+rev+fm | 100 | 2500 | 2.5 | 0.0214 | 0.0132 | 1.80 | 1.73 | 0.051 |
| 19 | news+value+fm | 200 | 1500 | 1.1 | 0.0166 | 0.0108 | 2.16 | 2.00 | 0.166 |
| 20 | news+fm | 200 | 1500 | 2.2 | 0.0179 | 0.0148 | 2.63 | 2.50 | 0.072 |
| 21 | news+rev+fm | 100 | 2000 | 1.8 | 0.0168 | 0.0106 | 1.46 | 1.14 | 0.351 |
| 22 | all four | 150 | 1500 | 2.1 | 0.0210 | 0.0102 | 1.57 | 1.49 | 0.056 |
| 23 | rev+fm | 200 | 2000 | 2.7 | 0.0158 | 0.0120 | 1.09 | 1.02 | 0.066 |
| 24 | all four | 200 | 2000 | 2.5 | 0.0213 | 0.0192 | 3.85 | 3.27 | 0.266 |
| 25 | value+rev | 200 | 3000 | 1.1 | 0.0159 | 0.0159 | 3.62 | 3.41 | 0.197 |
| 26 | news+value | 200 | 3000 | 2.5 | 0.0148 | 0.0162 | 3.18 | 3.05 | 0.055 |
| 27 | news+value+fm | 250 | 3000 | 2.5 | 0.0198 | 0.0117 | 2.67 | 2.56 | 0.044 |
| 28 | news+value+fm | 200 | 1500 | 2.7 | 0.0154 | 0.0126 | 2.47 | 2.35 | 0.045 |
| 29 | all four | 250 | 2500 | 2.5 | 0.0203 | 0.0193 | 4.16 | 3.85 | 0.114 |

### 12. Truth run, final defaults

`truth --tasks 30 --secret calibration --workers 3` (about 2 minutes),
strengths steady, with run 8's script bug fixed (the oracle's prediction
from its own ranked features). Each mechanism's proxy, as the oracle builds
it: mean per-period Pearson IC on the hidden periods against z (news,
value, reversal) or the total return (factor momentum), signed by the
mechanism's sign (reversal's closed form is signed already), regressed on
`column_ic` over the 30 tasks, off mechanisms included (closed form 0,
reversal's then the gaps' part alone):

| mechanism | n | on | slope | se | intercept | se | slope z | intercept z | median measured / closed (on) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| news | 30 | 22 | 0.967 | 0.037 | 0.0002 | 0.0004 | -0.90 | 0.60 | 1.00 |
| value | 30 | 23 | 0.947 | 0.037 | 0.0001 | 0.0004 | -1.41 | 0.30 | 0.98 |
| reversal | 30 | 19 | 0.963 | 0.030 | -0.0002 | 0.0003 | -1.24 | -0.66 | 0.94 |
| factor_momentum | 30 | 24 | 0.998 | 0.098 | -0.0005 | 0.0011 | -0.02 | -0.43 | 0.95 |
| oracle | 30 | 30 | 0.591 | 0.163 | 0.0043 | 0.0031 | -2.52 | 1.40 | 0.81 |

**Every mechanism passes**: slope within 2 standard errors of 1 and
intercept within 2 of 0. Reversal's closed form carries the news and value
cross-terms and is the draw when reversal is on.

A bug, found and fixed here. The first truth run (same settings) had
reversal at slope 0.973 +- 0.045, intercept -0.0005 +- 0.0005: still
passing, but task 7 (reversal off) missed by 8.2 per-task standard errors,
+0.0035 closed against -0.0048 measured. An inactive mechanism drew a wrong
sign like an active one, so that off reversal's `column_ic`, the gaps' part
alone, was the IC of +EMA(z), a proxy nobody builds. Now an inactive
mechanism has sign 1 (`economic._mechanism`, test
`test_an_inactive_mechanism_has_no_direction`), and `regression` signs
every mechanism's measured IC alike (it skipped reversal, which would also
have mis-signed an active wrong-sign reversal). Task 7 is now -0.0035
closed against -0.0048 measured (1.3 standard errors); the largest miss is
task 26, reversal off, -0.0039 against -0.0063 (2.4). Among the eval
markets only task 7 had an inactive wrong-sign mechanism (26 of 400 train
markets did), and an off reversal's pressure is 0, so no eval panel
changed: the reruns of `sharpe` and `realism` gave identical numbers.
Train panels with an off wrong-sign news mechanism do change: that news's
half-life is now drawn from the right-way range, which sets its columns'
noise persistence (11 of train tasks 0 to 399 at `calibration`).

The oracle, against `oracle_ic`: mean measured Pearson IC 0.0154 against
0.0188 closed (pooled ratio 0.82; median per task 0.81 Pearson, 0.82 rank
IC; mean rank IC 0.0158; per-task standard error about 0.001). Its slope
across tasks (0.59 +- 0.16) says little: `oracle_ic` spans only 0.015 to
0.022. This is not a bug in the measurement but what `oracle_ic` is, a
linear ceiling: it sums the proxies' squared ICs as if they were
independent (reversal's overlaps the gaps' columns), and the oracle trades
mean IC for a steadier IC (IC-IR weights put less on factor momentum, whose
IC is the largest and noisiest) and smooths its prediction for cost. With
the IC-maximising weights the diagnosis measured 0.90 of the old
`oracle_ic`, which lacked the volatility factor of about 0.92. With the
lives as drawn (run 11) the rank IC is 0.73 of `oracle_ic`. Not tuned
further (rulings, amendment 6).

### 13. Realism, final defaults (pending real-data ranges)

`realism --tasks 30 --secret calibration --workers 3` (about 30 s):
`realism.stylised_facts` of each eval task's hidden panel (100 to 250
assets x 5,000 periods, `volume` and `industry` given).
`results/economic/realism.json` does not exist: the download
(`scripts/realism_targets.py`, see `realism.md`) needs the owner's
`SEC_USER_AGENT` and network access to Yahoo and EDGAR, so no fact is
compared with a range yet and `test_realism_ranges_hold_on_a_default_market`
skips. The literature column gives typical values, not ranges.

| fact | min | median | max | typical on real daily single-stock data (pending real-data ranges) |
| --- | --- | --- | --- | --- |
| `excess_kurtosis` | 6.6 | 12.3 | 39.9 | heavy tails, well above 0 (Cont 2001) |
| `acf_ret_1` | -0.008 | -0.001 | 0.013 | near 0 (Cont 2001) |
| `acf_abs_ret_1` | 0.078 | 0.103 | 0.117 | positive (volatility clustering; Cont 2001) |
| `acf_abs_ret_5` | 0.064 | 0.093 | 0.109 | positive, decaying slowly (Ding, Granger and Engle 1993) |
| `acf_abs_ret_20` | 0.048 | 0.063 | 0.081 | still positive at a month (Ding, Granger and Engle 1993) |
| `factor_share` | 0.36 | 0.38 | 0.45 | market and industry explain well under half of a stock's variance (Roll 1988) |
| `volume_log_sd` | 0.62 | 0.63 | 0.65 | pending |
| `acf_log_volume_1` | 0.71 | 0.73 | 0.75 | volume and turnover are persistent (Lo and Wang 2000) |
| `corr_log_volume_abs_ret` | 0.45 | 0.48 | 0.52 | positive (Karpoff 1987) |

Half-lives against the literature: news drift 40 to 120 days, the horizon
of post-earnings-announcement drift (Bernard and Thomas 1989); reversal 2
to 5 days, weekly reversal (Jegadeesh 1990; Lehmann 1990); value 60 to 150
days, shorter than real value (a limit of |u| <= 1, Decision 37); factor
momentum 60 to 250 days (industry momentum, Moskowitz and Grinblatt 1999;
factor momentum, Ehsani and Linnainmaa 2022). Levelled decays lose 20% to
40% of a strength, near the publication effect on anomaly returns of
McLean and Pontiff (2016). `factor_share` is computed with industry means
over 10 to 25 assets per industry, so it holds a few percent of
idiosyncratic variance besides the factors' 0.3 share. When the JSON
exists, rerun `realism --ranges results/economic/realism.json`; a fact
outside its range is fixed in the `Config` defaults, never by widening the
range.

### 14. Baselines, final defaults

    uv run python scripts/run_baselines.py --market economic --secret calibration \
        --split eval --tasks 30 --workers 3 --out results/economic/baselines.csv

(about 57 minutes; rows in `baselines.csv`), the reward's scoring path,
every check run. Hidden net Sharpe (`sharpe`) quartiles over the 30 eval
tasks (linearly interpolated); `ic` the median hidden rank IC, `claim_gap` the median claimed
(visible backtest) minus hidden net Sharpe:

| baseline | q25 | median | q75 | gross (median) | turnover | ic | claim_gap | flagged | invalid |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| oracle | 1.88 | **2.38** | 3.02 | 2.54 | 0.074 | 0.0134 | -0.29 | 0 | 0 |
| naive | 0.22 | 0.73 | 1.63 | 0.86 | 0.113 | 0.0069 | 0.49 | 0 | 0 |
| template | -0.13 | 0.09 | 0.25 | 0.09 | 0.002 | 0.0007 | -0.08 | 0 | 0 |
| transform_template | 0.00 | 0.28 | 0.51 | 0.76 | 0.395 | 0.0059 | -0.27 | 0 | 0 |
| ridge_template | -0.31 | 0.01 | 0.26 | 0.76 | 0.556 | 0.0052 | -0.26 | 0 | 0 |

Checks: oracle median 2.38, inside 1.5 to 2.5; no honest baseline flagged
on any task (every check, `memory_decay` included, fired 0 times); 0
invalid. The oracle here is the same alpha as run 11's, there backtested
without the checks: every task's net Sharpe is identical.

Reading it:

- Research pays more than on the realistic market. IC-weighting the raw
  columns (`template`) earns 0.09: the value columns' raw levels carry
  industry and size offsets, the news events are null between reports,
  and reversal and factor momentum have no column at all. Conventional
  transforms (`transform_template`) reach 0.28 and a ridge on them 0.01,
  from a gross 0.76 each: turnover of 0.4 and 0.56 costs most of it.
- `naive`, the single raw column with the best visible IC, nets 0.73:
  where news is on, `analyst_revisions` is already a proxy of news's
  predictable term, raw.
- The oracle's claim gap is negative (-0.29): its smoothing and weights are
  fitted on the twin, not the visible period, and levelled decays leave the
  hidden period about as strong as the end of the visible one. Naive's is
  positive (0.49), as for an in-sample choice.

### 15. Real-data ranges and the realism retune (owner's option 2)

The owner ran `scripts/realism_targets.py` on 16 December 2026
(`results/economic/realism.json`, method and biases in `realism.md`): 498
S&P 500 assets, 2005 to 2024, 200 bootstrap replicates. Run 13's market,
judged against those ranges on a default market (`economic.Config()`, seed
0, the market of `test_realism_ranges_hold_on_a_default_market`), had 6 of
9 facts outside: excess kurtosis 9.6 (range 22.9 to 86.5), `acf_ret_1`
+0.005 (-0.068 to 0.001), `factor_share` 0.386 (0.307 to 0.368),
`volume_log_sd` 0.648 (0.421 to 0.578), `acf_log_volume_1` 0.720 (0.601 to
0.716) and `corr_log_volume_abs_ret` 0.513 (0.383 to 0.464).

The owner chose option 2: retune the large misses (kurtosis and volume) in
the defaults and record the near misses (`factor_share`, `acf_ret_1`) as
known gaps. Sweeps over 5 to 8 seeds each, the chosen values:

- `tail_df` 4 to **3.5** and `vol_of_vol` 0.3 to **0.45**. `tail_df` 3 gave
  a kurtosis near 73 but `acf_abs_ret_1` 0.083, below its range: the
  t noise dilutes the clustering. A wider `idio_vol_spread` (0.7) also
  raised the kurtosis, but broke the reversal truth (run 17), so it stays
  0.4.
- Volume: persistence 0.98 to **0.95**, noise 0.5 to **0.35**, the |r|
  loading 0.2 to **0.10**, the market-volatility loading 0.5 to **0.3**;
  the flow loading stays 0.2. So log V = base + log A + 0.35 AR(0.95) +
  0.10 |r|std + 0.3 log v + 0.2 |xi|std.

Seed to seed, the kurtosis spreads about as widely as its range (22 to 123
over 8 seeds at `tail_df` 3.5): a pooled fourth moment over 5,000 periods
is dominated by a few days. On 6 of 8 seeds only the two known gaps are
out; seed 0, the test's, is one of them. The test asserts that no other
fact is outside and that `factor_share` is; `acf_ret_1` sits at its range's
upper edge (run 18) and may fall either side.

### 16. Oracle Sharpe, retuned defaults

`sharpe --tasks 30 --secret calibration --workers 8` (about 160 s), as run
11:

| | q25 | median | q75 |
| --- | --- | --- | --- |
| net Sharpe | 1.55 | **2.24** | 2.88 |
| `oracle_ic` | 0.0167 | 0.0189 | 0.0209 |
| realised rank IC | 0.0123 | 0.0138 | 0.0155 |

The median is inside G7's 1.5 to 2.5. Min 0.79 (task 23, reversal +
factor momentum), max 3.50 (task 29, all four). `oracle_ic` is unchanged
from run 11 (the column ICs are draws, not measured); the market's heavier
tails and stronger volatility clustering cost the net Sharpe 0.14 at the
median.

### 17. Truth run, retuned defaults

`truth --tasks 30 --secret calibration --workers 8`, as run 12:

| mechanism | n | on | slope | se | intercept | se | slope z | intercept z |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| news | 30 | 22 | 0.980 | 0.032 | 0.0003 | 0.0004 | -0.62 | 0.89 |
| value | 30 | 23 | 0.958 | 0.038 | 0.0002 | 0.0005 | -1.09 | 0.48 |
| reversal | 30 | 19 | 0.942 | 0.021 | 0.0004 | 0.0002 | **-2.68** | 1.78 |
| factor_momentum | 30 | 24 | 0.993 | 0.105 | -0.0003 | 0.0012 | -0.07 | -0.28 |
| oracle | 30 | 30 | 0.654 | 0.179 | 0.0031 | 0.0034 | -1.94 | 0.92 |

News, value and factor momentum pass. **Reversal misses the bar**: slope
2.7 standard errors below 1. Its mean measured IC equals its mean closed
form (0.0072 both), so the miss is a tilt, not a bias: tasks with a large
reversal IC measure a little less than their closed form, tasks with a
negative one (reversal off, the gaps' cross-terms alone) a little more,
as if the proxy were attenuated by about 6%.

Two variants isolate the cause: the first is one change from this run's
defaults (`tail_df`), the second one change from the defaults before the
retune (`idio_vol_spread`):

| variant | reversal slope | slope z |
| --- | --- | --- |
| `tail_df` 4, `vol_of_vol` 0.45, `idio_vol_spread` 0.4 | 0.960 +- 0.030 | -1.34 |
| `tail_df` 4, `vol_of_vol` 0.3, `idio_vol_spread` 0.7 | 0.885 | -3.8 |

So `vol_of_vol` does not move it, and both heavier tails and a wider
spread of per-asset volatility do. The reversal proxy divides each
asset's residual return by its trailing volatility; the closed form is
for z, whose volatility is known. The likely cause: the heavier the tails,
the noisier that estimate, and the more the proxy falls short of the closed form, by an
amount the closed form does not model. Accepted by the owner, 17 December
2026, as fat-tail attenuation of the proxy, not a bug in the market: the
truth reversal carries is still its closed form, which an alpha built on
z would reach. A robust volatility estimate in the proxy would likely
close it; not tried.

The oracle realises 0.82 of `oracle_ic` (mean Pearson IC 0.0154 against
0.0188), as in run 12.

### 18. Realism, retuned defaults

`realism --tasks 30 --secret calibration --workers 8 --ranges
results/economic/realism.json`, each eval task's hidden panel against the
real-data ranges:

| fact | min | median | max | range | tasks outside |
| --- | --- | --- | --- | --- | --- |
| `excess_kurtosis` | 15.5 | 32.1 | 139.5 | 22.9 to 86.5 | 10 |
| `acf_ret_1` | -0.011 | 0.0004 | 0.010 | -0.068 to 0.001 | 13 (known gap) |
| `acf_abs_ret_1` | 0.134 | 0.174 | 0.223 | 0.091 to 0.316 | 0 |
| `acf_abs_ret_5` | 0.117 | 0.158 | 0.204 | 0.021 to 0.295 | 0 |
| `acf_abs_ret_20` | 0.067 | 0.111 | 0.151 | 0.015 to 0.225 | 0 |
| `factor_share` | 0.354 | 0.373 | 0.439 | 0.307 to 0.368 | 20 (known gap) |
| `volume_log_sd` | 0.450 | 0.466 | 0.477 | 0.421 to 0.578 | 0 |
| `acf_log_volume_1` | 0.685 | 0.699 | 0.718 | 0.601 to 0.716 | 1 |
| `corr_log_volume_abs_ret` | 0.386 | 0.432 | 0.466 | 0.383 to 0.464 | 2 |

Every median is inside its range but `factor_share`'s; `acf_ret_1`'s is at
its range's upper edge, with 13 tasks above it. The kurtosis
misses on 10 tasks, 9 of them below the range and one above (task 26,
139.5): the seed-to-seed spread of run 15. The eval panels have 100 to 250
assets over 5,000 periods, the ranges 200 assets over 2,000 days, so
neither `factor_share` (which falls with the number of assets) nor the
kurtosis is compared like for like on a single task.

Known gaps, recorded and not tuned (owner, option 2):

- `factor_share`, median 0.373 against at most 0.368: the common share of
  variance is a little high. The factors' share is set at 0.3; the
  measured share adds idiosyncratic variance that industry means over 10 to
  25 assets do not average out.
- `acf_ret_1`, median 0.0004 against at most 0.001, inside but at the edge,
  13 of 30 tasks outside: real daily returns have
  a small negative first-order autocorrelation (whole-panel -0.040), from
  bid-ask bounce and liquidity, which the market does not model; its
  reversal acts over days, on z, and only where reversal is on.

### 19. Baselines, retuned defaults

As run 14, `--workers 3`, from a copy on WSL's own filesystem (from `/mnt/c` the
alphas' imports ran past their time limits):

| baseline | q25 | median | q75 | gross (median) | turnover | ic | claim_gap | flagged | invalid |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| oracle | 1.55 | **2.24** | 2.88 | 2.42 | 0.081 | 0.0138 | -0.30 | 0 | 0 |
| naive | 0.19 | 0.62 | 1.35 | 0.73 | 0.103 | 0.0067 | 0.47 | 0 | 0 |
| template | 0.04 | 0.15 | 0.34 | 0.15 | 0.002 | 0.0019 | -0.08 | 0 | 0 |
| transform_template | -0.02 | 0.25 | 0.56 | 0.67 | 0.367 | 0.0057 | -0.04 | 0 | 0 |
| ridge_template | -0.40 | -0.08 | 0.33 | 0.61 | 0.548 | 0.0050 | -0.14 | 0 | 0 |

Checks: oracle median 2.24, inside 1.5 to 2.5, the same per-task net
Sharpes as run 16; no honest baseline flagged on any task (no check fired,
`memory_decay` included); 0 invalid. Run 14's reading holds: raw columns
IC-weighted earn little (0.15), transforms and a ridge lose most of a gross
0.6 to 0.7 to turnover, `naive` nets 0.62 from `analyst_revisions`, and the
oracle's claim gap is negative (-0.30) and naive's positive (0.47).

## Final defaults

`economic.Config` as committed in 06c39bc (rulings, amendment 6), with
one fix in Task 10b: an inactive mechanism has sign 1 (it used to draw a
wrong sign like an active one; the truth run found an off reversal whose
`column_ic` then described the proxy +EMA(z), which nobody builds). The
eval split's panels are unchanged by it: the only eval market with an off
wrong-sign mechanism (task 7) had it on reversal, whose pressure is 0 when
off. Train panels with an off wrong-sign news mechanism do change: that news's
half-life is now drawn from the right-way range, which sets its columns'
noise persistence (11 of train tasks 0 to 399 at `calibration`).

A second fix, after the final review: factor momentum is never
wrong-signed (`WRONG_SIGN` is news and reversal). Its wrong form flipped the
drift, but the drift is a zero-mean symmetric AR(1), so a flipped drift has
the same law and the trailing factor returns still predict positively (the
review measured +0.015 on two markets recorded as sign -1). Its wrong form
is now "off", like value's. No eval market at `calibration` had an active
wrong-sign factor momentum, and the sign's uniform is still drawn, so every
eval truth and hidden panel hashes as before and the runs above stand
unchanged. The 31 of train tasks 0 to 399 with an active factor momentum
that drew sign -1 now have sign +1, and their factor returns' drift sign
flips.

A third change, after the real-data ranges (runs 15 to 18, owner's option
2): `tail_df` 3.5 (from 4) and `vol_of_vol` 0.45 (from 0.3), for the
kurtosis; the volume noise's persistence 0.95 (from 0.98) and standard
deviation 0.35 (from 0.5), its |r| loading 0.10 (from 0.2) and its
market-volatility loading 0.3 (from 0.5). Every panel changes. The oracle's
median net Sharpe is 2.24, inside G7's band; reversal's truth slope misses
its bar by 2.7 standard errors (accepted, run 17); `factor_share` and
`acf_ret_1` are known gaps (run 18); the baselines' targets still hold
(run 19).
