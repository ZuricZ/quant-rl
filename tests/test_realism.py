"""Stylised facts: known answers on panels built to have them."""

import datetime as dt
import importlib.util
import json
import sys
import urllib.error
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from quantenv import realism

ROOT = Path(__file__).resolve().parent.parent
DAYS, ASSETS = 300, 200


def _script(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _panel(returns: np.ndarray, **columns: np.ndarray) -> pl.DataFrame:
    """A long panel from a (days, assets) array of returns."""
    days, assets = returns.shape
    return pl.DataFrame(
        {
            "date": np.repeat(np.arange(days), assets),
            "asset": np.tile(np.arange(assets), days),
            "ret": returns.ravel(),
        }
        | {name: values.ravel() for name, values in columns.items()}
    ).with_columns(pl.col("date").cast(pl.Date))


def _facts(frame: pl.DataFrame, **kwargs: str) -> realism.Facts:
    return realism.stylised_facts(frame, "date", "asset", "ret", **kwargs)


def test_iid_normal_returns_have_no_excess_kurtosis_or_autocorrelation():
    rng = np.random.default_rng(0)
    facts = _facts(_panel(rng.standard_normal((DAYS, ASSETS))))
    assert abs(facts["excess_kurtosis"]) < 0.1
    assert abs(facts["acf_ret_1"]) < 0.02
    assert abs(facts["acf_abs_ret_1"]) < 0.02


def test_clustered_volatility_shows_in_abs_returns():
    rng = np.random.default_rng(1)
    log_vol = np.zeros((DAYS, ASSETS))
    for day in range(1, DAYS):
        log_vol[day] = 0.95 * log_vol[day - 1] + 0.3 * rng.standard_normal(ASSETS)
    facts = _facts(_panel(np.exp(log_vol) * rng.standard_normal((DAYS, ASSETS))))
    assert facts["acf_abs_ret_1"] > 0.1
    assert facts["acf_abs_ret_1"] > facts["acf_abs_ret_20"]
    assert facts["excess_kurtosis"] > 0.5


def test_factor_share_of_pure_group_returns_is_one():
    rng = np.random.default_rng(2)
    effects = rng.standard_normal((DAYS, 10))
    returns = np.repeat(effects, ASSETS // 10, axis=1)
    groups = np.tile(np.repeat(np.arange(10), ASSETS // 10), (DAYS, 1))
    facts = _facts(_panel(returns, industry=groups), group="industry")
    assert facts["factor_share"] == pytest.approx(1.0)


def test_factor_share_of_idiosyncratic_returns_is_small():
    rng = np.random.default_rng(3)
    facts = _facts(_panel(rng.standard_normal((DAYS, ASSETS))))
    assert facts["factor_share"] < 0.02


def test_volume_facts_follow_a_log_volume_driven_by_returns():
    rng = np.random.default_rng(4)
    returns = rng.standard_normal((DAYS, ASSETS))
    volume = np.exp(1.0 * np.abs(returns) + 0.5 * rng.standard_normal((DAYS, ASSETS)))
    facts = _facts(_panel(returns, volume=volume), volume="volume")
    assert facts["corr_log_volume_abs_ret"] > 0.3
    assert abs(facts["acf_log_volume_1"]) < 0.05
    assert facts["volume_log_sd"] > 0.5


def test_facts_without_volume_have_no_volume_keys():
    rng = np.random.default_rng(5)
    facts = _facts(_panel(rng.standard_normal((DAYS, 5))))
    assert not {k for k in facts if "volume" in k}


def test_outside_lists_only_violations():
    ranges = {"a": (0.0, 1.0), "b": (-1.0, 1.0), "c": (0.0, 1.0)}
    facts = {"a": 2.0, "b": 0.5, "d": 99.0, "c": float("nan")}
    assert realism.outside(facts, ranges) == {
        "a": 2.0,
        "c": pytest.approx(float("nan"), nan_ok=True),
    }


def test_load_ranges_reads_tuples(tmp_path: Path):
    path = tmp_path / "realism.json"
    path.write_text(
        json.dumps({"facts": {}, "ranges": {"a": [0.1, 0.2]}, "source": {}})
    )
    assert realism.load_ranges(path) == {"a": (0.1, 0.2)}


# The one-off script that derives the ranges: its pure parts, on synthetic data.
realism_targets = _script("realism_targets")


def test_widen_adds_a_quarter_of_the_width_each_side():
    assert realism_targets.widen(1.0, 3.0) == pytest.approx((0.5, 3.5))


def test_ranges_are_widened_bootstrap_percentiles():
    # 101 replicates of 0..100: the 5th and 95th percentiles are 5 and 95.
    samples = [{"a": float(i), "b": 1.0} for i in range(101)]
    ranges = realism_targets.ranges_from_samples(samples)
    assert ranges["a"] == pytest.approx((5 - 22.5, 95 + 22.5))
    assert ranges["b"] == pytest.approx((1.0, 1.0))


def test_ranges_ignore_nan_replicates():
    samples = [{"a": float(i)} for i in range(101)] + [{"a": float("nan")}]
    assert realism_targets.ranges_from_samples(samples)["a"] == pytest.approx(
        (-17.5, 117.5)
    )


def test_bootstrap_draws_assets_and_a_consecutive_window():
    rng = np.random.default_rng(6)
    frame = _panel(rng.standard_normal((50, 30)))
    shapes = realism_targets.bootstrap(
        frame,
        "asset",
        lambda sub: (
            sub["asset"].n_unique(),
            sub["date"].n_unique(),
            sub["date"].max() - sub["date"].min(),
        ),
        replicates=5,
        assets=10,
        timestamp="date",
        days=20,
    )
    assert len(shapes) == 5
    assert all(n_assets == 10 and n_days == 20 for n_assets, n_days, _ in shapes)
    assert all(span.days == 19 for _, _, span in shapes)


def test_bootstrap_ranges_cover_the_full_sample_fact():
    rng = np.random.default_rng(7)
    frame = _panel(rng.standard_normal((100, 40)))

    def facts(sub: pl.DataFrame) -> realism.Facts:
        return _facts(sub)

    ranges = realism_targets.ranges_from_samples(
        realism_targets.bootstrap(
            frame, "asset", facts, replicates=30, assets=40, timestamp="date", days=60
        )
    )
    assert realism.outside(_facts(frame), ranges) == {}


def test_script_refuses_to_run_without_a_user_agent(monkeypatch, tmp_path: Path):
    monkeypatch.delenv("SEC_USER_AGENT", raising=False)
    with pytest.raises(SystemExit, match="SEC_USER_AGENT"):
        realism_targets.main(
            ["--cache", str(tmp_path / "c"), "--out", str(tmp_path / "o.json")]
        )
    assert not (tmp_path / "c").exists()


def test_parse_constituents_reads_the_wikipedia_table():
    page = """<table id="constituents"><tr><th>Symbol</th><th>Security</th><th>GICS Sector</th><th>CIK</th></tr>
    <tr><td><a>BRK.B</a></td><td>Berkshire</td><td>Financials</td><td>0001067983</td></tr>
    <tr><td>AAPL</td><td>Apple</td><td>Information Technology</td><td>0000320193</td></tr></table>
    <table id="other"><tr><td>x</td></tr></table>"""
    assert realism_targets.parse_constituents(page).to_dicts() == [
        {"ticker": "BRK-B", "sector": "Financials", "cik": 1067983},
        {"ticker": "AAPL", "sector": "Information Technology", "cik": 320193},
    ]


def _company() -> dict:
    def entry(start, end, val, form, filed):
        return {"start": start, "end": end, "val": val, "form": form, "filed": filed}

    return {
        "facts": {
            "us-gaap": {
                "NetIncomeLoss": {
                    "units": {
                        "USD": [
                            entry(
                                "2019-01-01", "2019-12-31", 10.0, "10-K", "2020-02-01"
                            ),
                            entry(
                                "2019-01-01", "2019-12-31", 11.0, "10-K", "2021-02-01"
                            ),
                            entry(
                                "2019-10-01", "2019-12-31", 3.0, "10-K", "2020-02-01"
                            ),
                            entry(
                                "2020-01-01", "2020-03-31", 2.0, "10-Q", "2020-05-01"
                            ),
                        ]
                    }
                }
            }
        }
    }


def test_annual_values_keeps_full_year_10k_entries_latest_filing():
    got = realism_targets.annual_values(
        _company(), "us-gaap", "NetIncomeLoss", "USD", "X"
    )
    assert got.to_dicts() == [
        {"ticker": "X", "end": dt.date(2019, 12, 31), "value": 11.0}
    ]


def test_annual_values_of_a_missing_concept_is_empty():
    assert realism_targets.annual_values(
        _company(), "dei", "Nope", "shares", "X"
    ).is_empty()


def test_valuation_ratios_divide_by_market_value():
    end = dt.date(2019, 12, 31)

    def one(value: float) -> pl.DataFrame:
        return pl.DataFrame({"ticker": ["X"], "end": [end], "value": [value]})

    prices = pl.DataFrame(
        {
            "ticker": ["X", "X"],
            "date": [dt.date(2019, 12, 30), dt.date(2020, 1, 2)],
            "close": [10.0, 99.0],
        }
    )
    got = realism_targets.valuation_ratios(prices, one(500.0), one(-50.0), one(100.0))
    assert got.row(0, named=True) == {
        "ticker": "X",
        "end": end,
        "book_to_price": 0.5,
        "earnings_yield": -0.05,
    }


def test_fundamental_facts_skew_and_share_positive():
    frame = pl.DataFrame(
        {
            "book_to_price": [1.0, 2.0, 3.0, 10.0],
            "earnings_yield": [-1.0, 1.0, 2.0, None],
        }
    )
    facts = realism_targets.fundamental_facts(frame)
    assert facts["book_to_price_skew"] > 0
    assert facts["book_to_price_positive"] == 1.0
    assert facts["earnings_yield_positive"] == pytest.approx(2 / 3)


def test_factor_share_ignores_null_returns():
    rng = np.random.default_rng(8)
    frame = _panel(rng.standard_normal((50, 20)))
    nulled = frame.with_columns(
        pl.when(pl.col("asset") == 0).then(None).otherwise(pl.col("ret")).alias("ret")
    )
    assert _facts(nulled)["factor_share"] == pytest.approx(
        _facts(frame.filter(pl.col("asset") != 0))["factor_share"]
    )


def test_factor_share_skips_a_timestamp_whose_returns_are_all_zero():
    # A market holiday in vendor data: every return 0, nothing to explain.
    rng = np.random.default_rng(9)
    returns = rng.standard_normal((50, 20))
    frame = _panel(returns)
    holiday = returns.copy()
    holiday[10] = 0.0
    want = _facts(frame.filter(pl.col("date") != pl.lit(10).cast(pl.Date)))
    got = _facts(_panel(holiday))["factor_share"]
    assert got == pytest.approx(want["factor_share"])


def _http_error(code: int) -> urllib.error.HTTPError:
    return urllib.error.HTTPError("https://data.sec.gov", code, "error", None, None)


def _constituents() -> pl.DataFrame:
    return pl.DataFrame({"ticker": ["X"], "cik": [1]})


def test_missing_company_facts_are_skipped_only_on_404(monkeypatch, tmp_path: Path):
    def fetch(url, agent, cache):
        raise _http_error(404)

    monkeypatch.setattr(realism_targets, "_fetch", fetch)
    with pytest.raises(RuntimeError, match="EDGAR"):
        realism_targets.download_fundamentals(
            _constituents(), pl.DataFrame(), "agent", tmp_path
        )


@pytest.mark.parametrize("code", [403, 429])
def test_other_http_errors_are_raised(monkeypatch, tmp_path: Path, code: int):
    def fetch(url, agent, cache):
        raise _http_error(code)

    monkeypatch.setattr(realism_targets, "_fetch", fetch)
    with pytest.raises(urllib.error.HTTPError):
        realism_targets.download_fundamentals(
            _constituents(), pl.DataFrame(), "agent", tmp_path
        )
