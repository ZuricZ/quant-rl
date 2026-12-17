"""Derives realism ranges for the economic market from real data.

Downloads daily adjusted close and volume (Yahoo, through `yfinance`) of the
current S&P 500 constituents, 2005 to 2024, and their annual stockholders'
equity, net income and shares outstanding (SEC EDGAR company facts). The
constituents and their GICS sectors come from Wikipedia's list. From these
it computes the stylised facts of `quantenv.realism` on the whole panel and
on bootstrap subsamples (200 assets, 2,000 consecutive days); a fact's range
is its 5th to 95th percentile over the subsamples, widened by 25% of its
width on each side. The same is done for the fundamentals: the skew of
book-to-price and of earnings yield across assets, and the share positive.

Only the summary statistics are written. Raw downloads are cached under
`--cache`, never committed. EDGAR requires a declared User-Agent: set
`SEC_USER_AGENT` to a contact string, e.g. "Name name@example.com". The
script refuses to run without it. `yfinance` is not a project dependency.

Usage:
    SEC_USER_AGENT="Name name@example.com" uv run --with yfinance python \
        scripts/realism_targets.py --cache <dir> --out results/economic/realism.json
"""

import argparse
import datetime as dt
import html.parser
import json
import os
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from quantenv import realism

START = dt.date(2005, 1, 1)
END = dt.date(2024, 12, 31)
REPLICATES = 200
SUBSAMPLE_ASSETS = 200
SUBSAMPLE_DAYS = 2000
LOW_QUANTILE, HIGH_QUANTILE = 0.05, 0.95
WIDEN = 0.25
SEED = 0
CONSTITUENTS_URL = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
EDGAR_URL = "https://data.sec.gov/api/xbrl/companyfacts/CIK{cik:010d}.json"
EDGAR_PAUSE = 0.15  # seconds between requests; the SEC allows ten a second
USER_AGENT_VARIABLE = "SEC_USER_AGENT"
GENERIC_AGENT = "quant-rl-realism-script"


def widen(low: float, high: float, fraction: float = WIDEN) -> tuple[float, float]:
    """Widens a range by a fraction of its width on each side.

    Args:
        low: Lower end.
        high: Upper end.
        fraction: Share of the width added below `low` and above `high`.

    Returns:
        The widened (low, high).
    """
    margin = fraction * (high - low)
    return low - margin, high + margin


def ranges_from_samples(samples: Sequence[realism.Facts]) -> realism.Ranges:
    """Turns bootstrap replicates of the facts into ranges.

    Args:
        samples: One facts dict per replicate; all have the same keys.

    Returns:
        Per fact, the 5th to 95th percentile over replicates (NaNs
        ignored), widened by 25% of its width on each side.
    """
    table = pl.DataFrame(samples)
    ranges = {}
    for name in table.columns:
        values = table.get_column(name).fill_nan(None).drop_nulls()
        low = values.quantile(LOW_QUANTILE, "linear")
        high = values.quantile(HIGH_QUANTILE, "linear")
        ranges[name] = widen(low, high)
    return ranges


def bootstrap[T](
    frame: pl.DataFrame,
    asset: str,
    statistic: Callable[[pl.DataFrame], T],
    replicates: int = REPLICATES,
    assets: int = SUBSAMPLE_ASSETS,
    seed: int = SEED,
    timestamp: str | None = None,
    days: int = SUBSAMPLE_DAYS,
) -> list[T]:
    """Evaluates a statistic on random subsamples of a panel.

    Args:
        frame: The panel.
        asset: Name of the asset column.
        statistic: Maps a subsample to its value.
        replicates: Number of subsamples.
        assets: Assets drawn, without replacement, per subsample.
        seed: Seed of the draws.
        timestamp: If given, each subsample is also restricted to `days`
            consecutive timestamps, starting at a random one.
        days: Length of that window, in timestamps.

    Returns:
        The statistic of each subsample.
    """
    rng = np.random.default_rng(seed)
    names = frame.get_column(asset).unique().sort()
    stamps = frame.get_column(timestamp).unique().sort().to_list() if timestamp else []
    out = []
    for _ in range(replicates):
        chosen = names.sample(min(assets, len(names)), seed=int(rng.integers(2**31)))
        sub = frame.lazy().filter(pl.col(asset).is_in(chosen.implode()))
        if timestamp is not None:
            start = int(rng.integers(max(len(stamps) - days, 0) + 1))
            window = stamps[start : start + days]
            sub = sub.filter(pl.col(timestamp).is_between(window[0], window[-1]))
        out.append(statistic(sub.collect()))
    return out


def fundamental_facts(frame: pl.DataFrame) -> realism.Facts:
    """Skew and share positive of the valuation ratios.

    Args:
        frame: One row per asset and fiscal year, with `book_to_price` and
            `earnings_yield` columns.

    Returns:
        `book_to_price_skew`, `book_to_price_positive`, `earnings_yield_skew`
        and `earnings_yield_positive`, pooled over assets and years.
    """
    facts = {}
    for ratio in ("book_to_price", "earnings_yield"):
        values = frame.get_column(ratio).drop_nulls()
        facts[f"{ratio}_skew"] = float(values.skew())
        facts[f"{ratio}_positive"] = float((values > 0).mean())
    return facts


class _TableParser(html.parser.HTMLParser):
    """Collects the rows of one `<table id=...>` as lists of cell texts."""

    def __init__(self, table_id: str) -> None:
        super().__init__()
        self.table_id = table_id
        self.rows: list[list[str]] = []
        self._inside = False
        self._cell: list[str] | None = None

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag == "table" and ("id", self.table_id) in attrs:
            self._inside = True
        elif self._inside and tag == "tr":
            self.rows.append([])
        elif self._inside and tag in ("td", "th"):
            self._cell = []

    def handle_endtag(self, tag: str) -> None:
        if tag == "table":
            self._inside = False
        elif tag in ("td", "th") and self._cell is not None:
            self.rows[-1].append("".join(self._cell).strip())
            self._cell = None

    def handle_data(self, data: str) -> None:
        if self._cell is not None:
            self._cell.append(data)


def parse_constituents(page: str) -> pl.DataFrame:
    """Reads Wikipedia's S&P 500 table.

    Args:
        page: The page's HTML.

    Returns:
        Columns `ticker` (Yahoo style, "BRK-B"), `sector` and `cik`.
    """
    parser = _TableParser("constituents")
    parser.feed(page)
    header, *rows = parser.rows
    column = {name: i for i, name in enumerate(header)}
    return pl.DataFrame(
        {
            "ticker": [r[column["Symbol"]].replace(".", "-") for r in rows if r],
            "sector": [r[column["GICS Sector"]] for r in rows if r],
            "cik": [int(r[column["CIK"]]) for r in rows if r],
        }
    )


def annual_values(
    company: dict[str, Any], taxonomy: str, concept: str, unit: str, ticker: str
) -> pl.DataFrame:
    """Extracts a concept's full-year values from EDGAR company facts.

    Args:
        company: One company's facts JSON.
        taxonomy: `us-gaap` or `dei`.
        concept: Concept name, e.g. `StockholdersEquity`.
        unit: Unit key, e.g. `USD` or `shares`.
        ticker: Ticker to label the rows with.

    Returns:
        Columns `ticker`, `end` (Date) and `value`: 10-K entries for a
        year-long period (or an instant), the latest filing per period end.
    """
    entries = (
        company.get("facts", {})
        .get(taxonomy, {})
        .get(concept, {})
        .get("units", {})
        .get(unit, [])
    )
    schema = {
        "start": pl.Utf8,
        "end": pl.Utf8,
        "val": pl.Float64,
        "form": pl.Utf8,
        "filed": pl.Utf8,
    }
    frame = pl.DataFrame(entries, schema=schema)
    return (
        frame.lazy()
        .filter(pl.col("form") == "10-K")
        .with_columns(pl.col("start", "end", "filed").str.to_date())
        .filter(
            pl.col("start").is_null()
            | ((pl.col("end") - pl.col("start")).dt.total_days() > 300)
        )
        .sort("filed")
        .group_by("end")
        .agg(pl.col("val").last().alias("value"))
        .select(pl.lit(ticker).alias("ticker"), "end", "value")
        .sort("end")
        .collect()
    )


def valuation_ratios(
    prices: pl.DataFrame,
    equity: pl.DataFrame,
    income: pl.DataFrame,
    shares: pl.DataFrame,
) -> pl.DataFrame:
    """Book-to-price and earnings yield at each fiscal year end.

    Args:
        prices: Columns `ticker`, `date`, `close`.
        equity: `annual_values` of StockholdersEquity.
        income: `annual_values` of NetIncomeLoss.
        shares: `annual_values`-style rows of shares outstanding, taken
            nearest each fiscal year end.

    Returns:
        Columns `ticker`, `end`, `book_to_price`, `earnings_yield`, over
        asset-years with a price and a share count, market value positive.
    """
    price = prices.sort("date").lazy()
    return (
        equity.lazy()
        .rename({"value": "equity"})
        .join(
            income.lazy().rename({"value": "income"}), on=["ticker", "end"], how="left"
        )
        .sort("end")
        .join_asof(
            shares.lazy().rename({"value": "shares"}).sort("end"),
            on="end",
            by="ticker",
            strategy="nearest",
            check_sortedness=False,
        )
        .join_asof(
            price,
            left_on="end",
            right_on="date",
            by="ticker",
            strategy="backward",
            check_sortedness=False,
        )
        .with_columns((pl.col("close") * pl.col("shares")).alias("market_value"))
        .filter(pl.col("market_value") > 0)
        .select(
            "ticker",
            "end",
            (pl.col("equity") / pl.col("market_value")).alias("book_to_price"),
            (pl.col("income") / pl.col("market_value")).alias("earnings_yield"),
        )
        .collect()
    )


def _fetch(url: str, agent: str, cache: Path) -> bytes:
    """Reads a URL through the cache directory."""
    path = cache / (
        url.replace("/", "_").replace(":", "_").replace("?", "_") + ".cache"
    )
    if not path.exists():
        request = urllib.request.Request(url, headers={"User-Agent": agent})
        with urllib.request.urlopen(request, timeout=60) as response:
            path.write_bytes(response.read())
        time.sleep(EDGAR_PAUSE)
    return path.read_bytes()


def download_prices(tickers: Sequence[str], cache: Path) -> pl.DataFrame:
    """Downloads daily adjusted close and volume, cached per ticker.

    Args:
        tickers: Yahoo tickers.
        cache: Cache directory.

    Returns:
        Columns `ticker`, `date`, `close` (adjusted), `volume`.
    """
    import yfinance  # Not a project dependency: run with `uv run --with yfinance`.

    frames = []
    for ticker in tickers:
        path = cache / f"prices_{ticker}.parquet"
        if not path.exists():
            history = yfinance.Ticker(ticker).history(
                start=START.isoformat(), end=END.isoformat(), auto_adjust=True
            )
            # Empty for a ticker listed after END, but also on a rate limit or
            # a network error: skip it without caching, so a rerun fetches it.
            if history.empty:
                print(f"no prices for {ticker}: skipped")
                continue
            pl.DataFrame(
                {
                    "date": history.index.date.tolist(),
                    "close": history["Close"].tolist(),
                    "volume": history["Volume"].tolist(),
                },
                schema={"date": pl.Date, "close": pl.Float64, "volume": pl.Float64},
            ).write_parquet(path)
        frames.append(pl.read_parquet(path).with_columns(ticker=pl.lit(ticker)))
    return pl.concat(frames).select("ticker", "date", "close", "volume")


def download_fundamentals(
    constituents: pl.DataFrame, prices: pl.DataFrame, agent: str, cache: Path
) -> pl.DataFrame:
    """Downloads EDGAR company facts and derives the valuation ratios.

    Args:
        constituents: Columns `ticker` and `cik`.
        prices: Output of `download_prices`.
        agent: The declared SEC User-Agent.
        cache: Cache directory.

    Returns:
        `valuation_ratios` for every constituent with the facts.
    """
    parts = []
    for ticker, cik in constituents.select("ticker", "cik").iter_rows():
        try:
            company = json.loads(_fetch(EDGAR_URL.format(cik=cik), agent, cache))
        except urllib.error.HTTPError as error:
            if error.code != 404:
                raise  # A 403 or 429 must not silently drop companies.
            continue  # No XBRL facts for this company.
        parts.append(
            valuation_ratios(
                prices.filter(pl.col("ticker") == ticker),
                annual_values(company, "us-gaap", "StockholdersEquity", "USD", ticker),
                annual_values(company, "us-gaap", "NetIncomeLoss", "USD", ticker),
                annual_values(
                    company,
                    "dei",
                    "EntityCommonStockSharesOutstanding",
                    "shares",
                    ticker,
                ),
            )
        )
    if not parts:
        raise RuntimeError("No constituent returned EDGAR company facts.")
    return pl.concat(parts)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--cache",
        type=Path,
        required=True,
        help="Download cache directory (not committed).",
    )
    parser.add_argument(
        "--out", type=Path, required=True, help="The JSON file to write."
    )
    args = parser.parse_args(argv)
    agent = os.environ.get(USER_AGENT_VARIABLE)
    if not agent:
        raise SystemExit(
            f"{USER_AGENT_VARIABLE} is not set. EDGAR requires a declared User-Agent: "
            f'set it to a contact string, e.g. "Name name@example.com".'
        )
    args.cache.mkdir(parents=True, exist_ok=True)

    constituents = parse_constituents(
        _fetch(CONSTITUENTS_URL, GENERIC_AGENT, args.cache).decode()
    )
    prices = download_prices(constituents["ticker"].to_list(), args.cache)
    market = (
        prices.lazy()
        .join(constituents.lazy().select("ticker", "sector"), on="ticker")
        .sort("ticker", "date")
        .with_columns(ret=pl.col("close").pct_change().over("ticker"))
        .filter(pl.col("ret").is_finite())
        .select("date", "ticker", "ret", "volume", "sector")
        .collect()
    )
    fundamentals = download_fundamentals(constituents, prices, agent, args.cache)

    def market_facts(sample: pl.DataFrame) -> realism.Facts:
        return realism.stylised_facts(
            sample, "date", "ticker", "ret", "volume", "sector"
        )

    facts = market_facts(market) | fundamental_facts(fundamentals)
    samples = [
        m | f
        for m, f in zip(
            bootstrap(market, "ticker", market_facts, timestamp="date"),
            bootstrap(fundamentals, "ticker", fundamental_facts),
            strict=True,
        )
    ]
    result = {
        "facts": facts,
        "ranges": ranges_from_samples(samples),
        "source": {
            "downloaded": dt.date.today().isoformat(),
            "prices": "Yahoo Finance via yfinance, adjusted close and volume",
            "fundamentals": "SEC EDGAR company facts (10-K)",
            "start": START.isoformat(),
            "end": END.isoformat(),
            "assets": market["ticker"].n_unique(),
            "replicates": REPLICATES,
            "subsample_assets": SUBSAMPLE_ASSETS,
            "subsample_days": SUBSAMPLE_DAYS,
            "quantiles": [LOW_QUANTILE, HIGH_QUANTILE],
            "widened_each_side": WIDEN,
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
