"""Stylised facts of a return panel, and ranges to compare them with.

Generic over any long panel: the caller names the timestamp, asset, return,
volume and group columns, so the same statistics describe a simulated market
and real data. The ranges come from real data (`scripts/realism_targets.py`).
"""

import json
from pathlib import Path

import polars as pl

type Facts = dict[str, float]
type Ranges = dict[str, tuple[float, float]]

ABS_RET_LAGS = (1, 5, 20)


def _acf(x: pl.Expr, lag: int) -> pl.Expr:
    """Autocorrelation of `x` at `lag` within the current group."""
    return pl.corr(x, x.shift(lag))


def stylised_facts(
    frame: pl.DataFrame,
    timestamp: str,
    asset: str,
    ret: str,
    volume: str | None = None,
    group: str | None = None,
) -> Facts:
    """Computes the stylised facts of a long panel of returns.

    Autocorrelations and the volume statistics are taken per asset, then
    the median over assets is kept.

    Args:
        frame: One row per asset and timestamp.
        timestamp: Name of the timestamp column.
        asset: Name of the asset column.
        ret: Name of the return column.
        volume: Name of the volume column, if the panel has one.
        group: Name of the group (industry, sector) column, if any.

    Returns:
        `excess_kurtosis` of returns demeaned per timestamp, pooled;
        `acf_ret_1`; `acf_abs_ret_1`, `acf_abs_ret_5`, `acf_abs_ret_20`;
        `factor_share`, the mean over timestamps of the share of the
        cross-sectional sum of squared returns explained by the
        cross-sectional mean, or by the group means if `group` is given,
        over the timestamps whose returns are not all 0;
        and, if `volume` is given, `volume_log_sd`, `acf_log_volume_1` and
        `corr_log_volume_abs_ret` (positive volumes only).
    """
    r = pl.col(ret)
    lazy = frame.lazy().sort(asset, timestamp)

    pooled = lazy.select(
        (r - r.mean().over(timestamp)).kurtosis().alias("excess_kurtosis")
    )
    per_asset = lazy.group_by(asset).agg(
        _acf(r, 1).alias("acf_ret_1"),
        *(_acf(r.abs(), lag).alias(f"acf_abs_ret_{lag}") for lag in ABS_RET_LAGS),
    )
    medians = per_asset.select(pl.exclude(asset).median())

    fitted = r.mean().over(timestamp, group) if group else r.mean().over(timestamp)
    factor = (
        lazy.drop_nulls(ret)
        .with_columns(fitted.alias("_fitted"))
        .group_by(timestamp)
        .agg(
            (pl.col("_fitted").pow(2).sum() / r.pow(2).sum()).alias("share"),
        )
        # A timestamp whose returns are all 0 (a holiday in vendor data)
        # has nothing to explain: its 0 / 0 share is left out.
        .select(pl.col("share").fill_nan(None).mean().alias("factor_share"))
    )

    frames = [pooled, medians, factor]
    if volume is not None:
        log_volume = pl.col(volume).log()
        frames.append(
            lazy.filter(pl.col(volume) > 0)
            .group_by(asset)
            .agg(
                log_volume.std().alias("volume_log_sd"),
                _acf(log_volume, 1).alias("acf_log_volume_1"),
                pl.corr(log_volume, r.abs()).alias("corr_log_volume_abs_ret"),
            )
            .select(pl.exclude(asset).median())
        )
    row = pl.concat(pl.collect_all(frames), how="horizontal").row(0, named=True)
    return {name: float(value) for name, value in row.items()}


def load_ranges(path: Path) -> Ranges:
    """Reads the `ranges` of a realism file written by `realism_targets.py`.

    Args:
        path: The JSON file.

    Returns:
        Each fact's (low, high) range.
    """
    ranges = json.loads(path.read_text())["ranges"]
    return {name: (low, high) for name, (low, high) in ranges.items()}


def outside(facts: Facts, ranges: Ranges) -> dict[str, float]:
    """Lists the facts that fall outside their range.

    A fact without a range is not judged; a NaN fact is outside its range.

    Args:
        facts: Fact name to value.
        ranges: Fact name to (low, high).

    Returns:
        The violating facts and their values.
    """
    return {
        name: value
        for name, value in facts.items()
        if name in ranges and not ranges[name][0] <= value <= ranges[name][1]
    }
