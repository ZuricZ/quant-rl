# Realism ranges for the economic market

Status: **the download has not been run.** `results/economic/realism.json` does
not exist yet. The session that built `quantenv/realism.py` and
`scripts/realism_targets.py` had a network policy that refuses
`query1.finance.yahoo.com`, `query2.finance.yahoo.com`, `www.sec.gov` and
`data.sec.gov`, and `SEC_USER_AGENT` was unset. No range below is invented;
what the real data should fill in is marked as pending, and what needs a
citation is marked TODO.

## Command to run (owner)

```
SEC_USER_AGENT="Name name@example.com" uv run --with yfinance python \
    scripts/realism_targets.py --cache <dir> --out results/economic/realism.json
```

`<dir>` holds the raw downloads and is never committed. `SEC_USER_AGENT` is the
owner's own contact string, which EDGAR requires; the script exits with an error
if it is unset. After the run, replace the "pending" lines below with the date
and the counts from the JSON's `source` block, and commit the JSON.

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
- Downloaded on: pending. Assets with data: pending.

## Method

Facts (`quantenv.realism.stylised_facts`) are computed on the whole panel and on
200 bootstrap subsamples of 200 assets over 2,000 consecutive days. Each range
is the 5th to 95th percentile of the subsamples, widened by 25% of its width on
each side. The fundamentals' facts (skew and share positive of book-to-price and
earnings yield) are bootstrapped over 200 assets, pooled over fiscal years.
`factor_share` falls with the number of assets (about one over the number of
assets for unrelated returns), so a simulated panel is compared with these
ranges at 200 assets.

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
