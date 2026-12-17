# Realism ranges for the economic market

Status: the download was run by the owner on 16 December 2026;
`results/economic/realism.json` holds the ranges and the whole panel's facts.
No range below is invented; the analyst-revision and short-interest ranges,
which need a citation, are still TODO.

## Command to run (owner)

```
SEC_USER_AGENT="Name name@example.com" uv run --with yfinance python \
    scripts/realism_targets.py --cache <dir> --out results/economic/realism.json
```

`<dir>` holds the raw downloads and is never committed. `SEC_USER_AGENT` is the
owner's own contact string, which EDGAR requires; the script exits with an error
if it is unset. Tickers with no history in the window (listed after it ends)
are skipped.

## Intended universe and dates

- Universe: the current S&P 500 constituents, taken from Wikipedia's list at run
  time, with their GICS sector (the `group` column) and CIK. About 500 assets.
  The brief's "S&P 1500" would add the mid and small cap indexes; the script
  reads only the S&P 500 table.
- Dates: daily bars, 2005-01-01 to 2024-12-31.
- Prices: Yahoo Finance through `yfinance`, `auto_adjust=True` (adjusted close,
  volume). Returns are simple close-to-close changes of the adjusted close.
- Fundamentals: SEC EDGAR company facts, 10-K entries only: `StockholdersEquity`
  and `NetIncomeLoss` (full-year periods, latest filing per period end) and
  `dei/EntityCommonStockSharesOutstanding`. Market value is the adjusted close
  at the fiscal year end times the share count nearest that date; book-to-price
  and earnings yield are equity and net income over market value.
- Downloaded on: 2026-12-16. Assets with data: 498 (FDXF, HONA, Q, SNDK and
  VYLR have no prices in the window).

## Method

Facts (`quantenv.realism.stylised_facts`) are computed on the whole panel and on
200 bootstrap subsamples of 200 assets over 2,000 consecutive days. Each range
is the 5th to 95th percentile of the subsamples, widened by 25% of its width on
each side. The fundamentals' facts (skew and share positive of book-to-price and
earnings yield) are bootstrapped over 200 assets, pooled over fiscal years.
`factor_share` falls with the number of assets (about one over the number of
assets for unrelated returns), so a simulated panel is compared with these
ranges at 200 assets.

## Ranges

Ranges from `realism.json` (5th to 95th percentile of 200 subsamples, widened),
with the whole panel's value:

| Fact | Range | Whole panel |
|---|---|---|
| `excess_kurtosis` | 22.89 to 86.48 | 50.96 |
| `acf_ret_1` | -0.0676 to 0.0010 | -0.040 |
| `acf_abs_ret_1` | 0.091 to 0.316 | 0.232 |
| `acf_abs_ret_5` | 0.021 to 0.295 | 0.209 |
| `acf_abs_ret_20` | 0.015 to 0.225 | 0.146 |
| `factor_share` | 0.307 to 0.368 | 0.304 |
| `volume_log_sd` | 0.421 to 0.578 | 0.565 |
| `acf_log_volume_1` | 0.601 to 0.716 | 0.726 |
| `corr_log_volume_abs_ret` | 0.383 to 0.464 | 0.396 |
| `book_to_price_skew` | -3.11 to 68.87 | 41.65 |
| `book_to_price_positive` | 0.935 to 0.974 | 0.953 |
| `earnings_yield_skew` | -61.94 to 76.63 | 56.05 |
| `earnings_yield_positive` | 0.905 to 0.939 | 0.922 |

Two whole-panel values fall outside their own ranges, which are for 200 assets
over 2,000 days: `factor_share` falls with the number of assets (498 here), and
log volume's autocorrelation rises with the length of the window (5,000 days),
since its slow level drifts more over a longer one.

## The simulated market against the ranges

The defaults were retuned to these ranges (`calibration.md`, runs 15 to 18;
owner's option 2): heavier return tails and more volatility of volatility for
the kurtosis, and a less persistent, less noisy log volume with smaller |r| and
market-volatility loadings. On the 30 eval tasks every fact's median is inside
its range but `factor_share`'s. Two facts are known gaps:

- `factor_share` (median 0.373, at most 0.368; 20 of 30 tasks outside): the
  common share of variance is a little high.
- `acf_ret_1` (median 0.0004, at most 0.001: inside, at the edge; 13 of 30
  tasks outside): real daily returns have a small
  negative first-order autocorrelation, from bid-ask bounce and liquidity,
  which the market does not model.

The kurtosis spreads from seed to seed about as widely as its range (15.5 to
139.5 over the eval tasks; 10 of 30 outside): a pooled fourth moment is set by
a few days. `test_realism_ranges_hold_on_a_default_market` checks one default
market (seed 0): no fact but the two known gaps may be outside, and
`factor_share` must be.

## Biases

- Survivorship: constituents are those of today. Firms delisted, acquired or
  dropped from the index between 2005 and 2024 are absent, and a firm that
  joined later enters with its earlier history, selected by its success.
  Returns are biased upward, and the tails of the return distribution
  (kurtosis) and the cross-section of valuation ratios (the share with negative
  earnings, the skew of book-to-price) are likely understated.
- Adjustment: `auto_adjust=True` folds splits and dividends into the close, so
  returns are total returns, not price returns. Market value uses the adjusted
  close times the reported shares, which mixes a dividend-adjusted price with an
  unadjusted share count; this shifts book-to-price by the cumulative dividend
  adjustment in early years (it does not change a ratio's sign).
- Volume: only the variance and autocorrelation of log volume, and its
  correlation with absolute returns, are used; a constant rescaling (split
  adjustment) leaves them unchanged.
- EDGAR: 10-K values are as last filed for the period (restatements included),
  not as first reported, and companies without XBRL facts for a concept drop
  out. Share counts are cover-page figures, not the fiscal-year-end count.

## Hand-entered ranges: analyst revisions and short interest

These are not available from the free sources above. The numeric ranges are
**TODO for the owner**: no specific published figure is cited here because none
could be given with confidence, and a guessed range would defeat the purpose.
The papers below exist and are the natural sources to read the figures from.

| Quantity | Range | Source to take it from |
|---|---|---|
| Analyst revisions (size and persistence of forecast revisions) | TODO | Chan, Jegadeesh and Lakonishok (1996), "Momentum Strategies", Journal of Finance 51(5), 1681-1713; Gleason and Lee (2003), "Analyst Forecast Revisions and Market Price Discovery", The Accounting Review 78(1), 193-225 |
| Short interest (cross-sectional mean and spread, as a share of shares outstanding) | TODO | Asquith, Pathak and Ritter (2005), "Short Interest, Institutional Ownership, and Stock Returns", Journal of Financial Economics 78(2), 243-276; Boehmer, Jones and Zhang (2008), "Which Shorts Are Informed?", Journal of Finance 63(2), 491-527 |

Once entered, each range goes into `results/economic/realism.json` under
`ranges` by hand, with the page or table it came from added here.
