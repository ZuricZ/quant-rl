"""Per-feature research diagnostics (`quantenv.analysis`)."""

import dataclasses
import datetime as dt
import functools
import math

import numpy as np
import polars as pl
import pytest
from conftest import SMALL_MARKET

from quantenv import analysis, scoring
from quantenv.alpha import AlphaError
from quantenv.panel import Panel, Schema
from quantenv.sources import synthetic

N_TIMESTAMPS, N_ASSETS = 600, 80


def _panel(timestamp: str = "timestamp", intraday: bool = False) -> Panel:
    """A panel whose `signal` predicts the target with correlation about
    0.2, a `noise` column, a `static` column constant over time per asset,
    and a `gappy` column that is null on half the rows."""
    rng = np.random.default_rng(0)
    n = N_TIMESTAMPS * N_ASSETS
    signal = rng.standard_normal(n)
    target = 0.2 * signal + rng.standard_normal(n)
    if intraday:
        stamps = pl.Series(
            [
                dt.datetime(2020, 1, 1) + dt.timedelta(minutes=5 * i)
                for i in range(N_TIMESTAMPS)
            ]
        )
    else:
        stamps = pl.Series(
            [dt.date(2020, 1, 1) + dt.timedelta(days=i) for i in range(N_TIMESTAMPS)]
        )
    frame = (
        pl.DataFrame({timestamp: stamps})
        .join(
            pl.DataFrame({"id": pl.arange(N_ASSETS, eager=True).cast(pl.UInt32)}),
            how="cross",
        )
        .with_columns(
            signal=pl.Series(signal),
            noise=pl.Series(rng.standard_normal(n)),
            static=pl.col("id").cast(pl.Float64),
            gappy=pl.when(pl.int_range(pl.len()) % 2 == 0).then(pl.Series(signal)),
            r=pl.Series(rng.standard_normal(n)),
            y=pl.Series(target),
        )
    )
    return Panel(
        frame, Schema(features=(), timestamp=timestamp, asset="id", ret="r", target="y")
    )


@pytest.fixture(scope="module")
def panel() -> Panel:
    return _panel()


def _analyze(panel: Panel, columns: list[str], engineered=None) -> analysis.Analysis:
    return analysis.analyze(
        panel, panel.observable if engineered is None else engineered, columns, 252.0
    )


def _assert_analysis_close(
    actual: analysis.Analysis, expected: analysis.Analysis
) -> None:
    """Asserts that two `Analysis` results agree.

    Every float is compared to a relative and absolute tolerance and every
    other field exactly, recursing through the dataclasses, tuples and dicts
    that `dataclasses.asdict` turns the analyses into. The worker path
    (`scoring.analyze`) and the in-process path (`analysis.analyze`) run the
    same polars reductions, but their parallel sum order is not
    deterministic, so floats can differ in the last digit.

    Args:
        actual: The analysis to check.
        expected: The reference analysis.
    """
    _assert_close(dataclasses.asdict(actual), dataclasses.asdict(expected), "analysis")


def _assert_close(actual: object, expected: object, path: str) -> None:
    """Recursively compares `actual` and `expected` (see `_assert_analysis_close`).

    Floats are compared with `pytest.approx`; NaN matches NaN (both mean "no
    value"). Dicts, tuples and lists are compared element-wise; everything
    else is compared for equality.

    Args:
        actual: A value from the analysis to check.
        expected: The corresponding value from the reference.
        path: Where the values sit, for the failure message.
    """
    if isinstance(actual, float) and isinstance(expected, float):
        if math.isnan(actual) and math.isnan(expected):
            return
        assert actual == pytest.approx(expected, rel=1e-9, abs=1e-12), (
            f"{path}: {actual!r} != {expected!r}"
        )
        return
    if isinstance(actual, dict) and isinstance(expected, dict):
        assert actual.keys() == expected.keys(), f"{path}: keys differ"
        for key in actual:
            _assert_close(actual[key], expected[key], f"{path}.{key!r}")
        return
    if isinstance(actual, (tuple, list)) and isinstance(expected, (tuple, list)):
        assert len(actual) == len(expected), f"{path}: lengths differ"
        for i, (a, e) in enumerate(zip(actual, expected)):
            _assert_close(a, e, f"{path}[{i}]")
        return
    assert actual == expected, f"{path}: {actual!r} != {expected!r}"


def test_signal_ic_and_quintiles(panel):
    (f,) = _analyze(panel, ["signal"]).features
    # Spearman of a 0.2-weighted normal signal: about 0.19.
    assert f.ic.mean == pytest.approx(0.19, abs=0.02)
    assert f.ic.periods == N_TIMESTAMPS
    assert f.ic.se == pytest.approx(
        math.sqrt((1 - 0.19**2) ** 2 / N_ASSETS / N_TIMESTAMPS), rel=0.3
    )
    assert f.monotone
    means = [e.mean for e in f.quantile_means]
    assert means == sorted(means)
    assert f.spread.mean == pytest.approx(means[-1] - means[0])
    assert f.spread.mean > 5 * f.spread.se
    # Fresh every period: no persistence, so it decays at once.
    assert abs(f.autocorrelation) < 0.05
    assert all(abs(f.decay[h]) < 0.02 for h in (2, 5, 10, 20))
    assert f.decay[1] == pytest.approx(f.ic.mean, abs=1e-3)
    # An independent ranking leaves a quintile about 80% of the time.
    assert all(t == pytest.approx(0.8, abs=0.05) for t in f.turnover)
    assert len(f.ic_by_year) == 2 and min(f.ic_by_year) > 0.1
    assert f.null_share == 0


def test_noise_is_insignificant(panel):
    (f,) = _analyze(panel, ["noise"]).features
    assert abs(f.ic.mean) < 4 * f.ic.se


def test_static_ranking_never_turns_over(panel):
    (f,) = _analyze(panel, ["static"]).features
    assert f.autocorrelation == pytest.approx(1.0)
    assert f.turnover == (0.0,) * analysis.QUANTILES


def test_nulls_count_against_coverage_and_are_left_out(panel):
    gappy, signal = _analyze(panel, ["gappy", "signal"]).features
    assert gappy.null_share == pytest.approx(0.5)
    assert gappy.ic.mean == pytest.approx(signal.ic.mean, abs=0.03)


def test_correlation_between_columns(panel):
    engineered = panel.observable.with_columns(neg=-pl.col("signal"))
    out = _analyze(panel, ["signal", "neg", "noise"], engineered)
    assert out.correlations[("signal", "neg")] == pytest.approx(-1.0)
    assert abs(out.correlations[("signal", "noise")]) < 0.02
    assert len(out.correlations) == 3


def test_nonfinite_values_are_nulls(panel):
    engineered = panel.observable.with_columns(
        inf=pl.when(pl.col("id") == 0).then(float("inf")).otherwise(pl.col("signal"))
    )
    (f,) = _analyze(panel, ["inf"], engineered).features
    assert f.null_share == pytest.approx(1 / N_ASSETS)
    assert math.isfinite(f.ic.mean)


@pytest.mark.parametrize(
    ("columns", "match"),
    [
        ([], "at least one"),
        (["signal"] * 2, "once"),
        ([f"c{i}" for i in range(analysis.MAX_COLUMNS + 1)], "at most"),
        (["missing"], "not a column"),
        (["y"], "not a feature"),
        (["id"], "not a feature"),
        (["text"], "not numeric"),
    ],
)
def test_bad_columns_are_refused(panel, columns, match):
    engineered = panel.observable.with_columns(text=pl.lit("a"))
    with pytest.raises(ValueError, match=match):
        _analyze(panel, columns, engineered)


def test_report_is_fixed_size_and_has_no_portfolio_numbers(panel):
    out = _analyze(panel, ["signal", "noise"])
    text = analysis.format_report(out)
    assert text.count("Rank IC vs y:") == 2
    assert "signal / noise" in text
    assert "sharpe" not in text.lower() and "p&l" not in text.lower()
    assert len(text.splitlines()) == 2 * 9 + 1


def test_intraday_timestamps_and_other_names():
    panel = _panel(timestamp="time", intraday=True)
    # Five-minute bars: far more periods per year than the panel has.
    out = analysis.analyze(panel, panel.observable, ["signal"], 252 * 78)
    (f,) = out.features
    assert f.ic.mean > 0.1
    assert f.ic_by_year == ()
    assert "fewer periods than one year" in analysis.format_report(out)


@pytest.mark.slow
def test_scoring_runs_features_in_a_worker():
    load = functools.partial(synthetic.visible_data, 0, SMALL_MARKET)
    code = (
        "class A(Alpha):\n"
        "    def features(self, df):\n"
        "        return df.with_columns(m=pl.col('ret').rolling_mean(5).over('asset'))\n"
        "    def predict(self, df):\n"
        "        return pl.col('m')\n"
    )
    out = scoring.analyze(code, ["m", "f00"], load)
    data = load()
    engineered = data.panel.observable.with_columns(
        m=pl.col("ret").rolling_mean(5).over("asset")
    )
    direct = analysis.analyze(
        data.panel, engineered, ["m", "f00"], data.periods_per_year
    )
    _assert_analysis_close(out, direct)
    with pytest.raises(AlphaError, match="not a column"):
        scoring.analyze(code, ["nope"], load)
    with pytest.raises(AlphaError, match="features raised"):
        scoring.analyze(code.replace("'ret'", "'nope'"), ["m"], load)


def test_pair_correlation_skips_undefined_periods(panel):
    warm = pl.when(
        pl.col("timestamp") >= pl.col("timestamp").min() + dt.timedelta(days=60)
    )
    engineered = panel.observable.with_columns(
        late=warm.then(pl.col("signal")), neg=-pl.col("signal")
    )
    out = _analyze(panel, ["late", "neg"], engineered)
    assert out.correlations[("late", "neg")] == pytest.approx(-1.0)


def test_short_panel_has_no_long_horizons():
    panel = _panel()
    short = panel.with_frame(
        panel.frame.filter(pl.col("timestamp") < dt.date(2020, 1, 11))
    )
    (f,) = _analyze(short, ["signal"]).features
    assert math.isnan(f.decay[20]) and math.isfinite(f.decay[5])


def test_standard_error_allows_for_serial_correlation():
    """Values that persist for 10 periods at a time carry about a tenth of
    the information of independent ones, so the standard error must be well
    above the iid one."""
    rng = np.random.default_rng(1)
    values = pl.Series("v", np.repeat(rng.standard_normal(100), 10))
    _, se, n = pl.select(
        e.alias(str(i)) for i, e in enumerate(analysis._estimate(pl.lit(values)))
    ).row(0)
    assert n == 1000
    assert se > 2 * values.std() / math.sqrt(n)
