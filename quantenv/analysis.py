"""Per-feature research diagnostics: what a quant studies before combining
features into an alpha.

For each named column of an engineered frame: its cross-sectional rank IC
against the target with a standard error, the IC by year, how the IC decays
with the horizon, how persistent its ranking is, how often its quintiles
turn over, the mean target per quintile (the conditional expectation), and
its coverage; and the rank correlation between the columns. Every estimate
comes with its standard error, Newey-West over its per-period values.

Nothing here builds a portfolio, so no diagnostic is a Sharpe ratio or a
P&L, and every output is a summary over assets: no per-asset values and no
rows. Generic over the data: the columns are named by the panel's schema and
the caller.
"""

import dataclasses
import itertools
import math

import polars as pl

from quantenv import checks
from quantenv.panel import Panel
from quantenv.walkforward import PREDICTION, Run

# Columns one analysis may report.
MAX_COLUMNS = 8
# Horizons of the IC decay, in periods: the IC of the feature at t against
# the one-period return h - 1 periods after the target.
DECAY_HORIZONS = (1, 2, 5, 10, 20)
# Cross-sectional buckets per period.
QUANTILES = 5
# Lags of the Newey-West standard errors, as the checks' bootstrap blocks.
NEWEY_WEST_LAGS = 20
_BP = 1e4
_X, _PREV, _Q, _PREV_Q = "_x", "_prev", "_q", "_prev_q"


@dataclasses.dataclass(frozen=True)
class Estimate:
    """A mean over periods and its standard error.

    Attributes:
        mean: Mean of the per-period values; NaN without any.
        se: Newey-West standard error of the mean (see `_estimate`); NaN
            without values.
        periods: Periods with a value.
    """

    mean: float
    se: float
    periods: int


@dataclasses.dataclass(frozen=True)
class FeatureStats:
    """Diagnostics of one column.

    Attributes:
        name: The column.
        ic: Per-period Spearman correlation across assets with the target.
            Periods where it is undefined (fewer than two values, or a
            constant column) are left out.
        ic_by_year: Mean IC of each block of consecutive periods, cut as
            `metrics.performance` cuts its years; empty for less than a year.
        decay: Horizon to mean IC against the one-period return h - 1
            periods after the target, over the periods with an IC, less the
            last h - 1 (`checks.ic_profile`).
        autocorrelation: Mean per-period Spearman correlation across assets
            of the column with its own value one period earlier.
        turnover: Per quantile, from the lowest: the mean share of the
            assets in it that are not in it one period later (a null value
            counts as leaving).
        quantile_means: Per quantile, from the lowest: the mean target of its
            assets, in basis points.
        spread: Mean target of the top quantile less the bottom one, in
            basis points.
        monotone: Whether the quantile means strictly rise or strictly fall.
        null_share: Share of rows where the column is null, NaN or infinite.
    """

    name: str
    ic: Estimate
    ic_by_year: tuple[float, ...]
    decay: dict[int, float]
    autocorrelation: float
    turnover: tuple[float, ...]
    quantile_means: tuple[Estimate, ...]
    spread: Estimate
    monotone: bool
    null_share: float


@dataclasses.dataclass(frozen=True)
class Analysis:
    """Diagnostics of several columns.

    Attributes:
        target: The target's column name.
        features: One entry per column, in the order asked.
        correlations: Per pair of columns, the mean per-period Spearman
            correlation across assets between them.
    """

    target: str
    features: tuple[FeatureStats, ...]
    correlations: dict[tuple[str, str], float]


def validate_columns(
    frame: pl.DataFrame, columns: list[str], reserved: set[str]
) -> None:
    """Checks that the columns can be analysed.

    Args:
        frame: The engineered frame.
        columns: The columns asked for.
        reserved: Names that are not features: the keys and the target.

    Raises:
        ValueError: If there are none, more than `MAX_COLUMNS`, repeats, or
            a column is missing, reserved or not numeric.
    """
    if not columns:
        raise ValueError("name at least one column")
    if len(columns) > MAX_COLUMNS:
        raise ValueError(f"at most {MAX_COLUMNS} columns per call, got {len(columns)}")
    if len(set(columns)) != len(columns):
        raise ValueError("each column may be named once")
    schema = frame.schema
    for name in columns:
        if name in reserved:
            raise ValueError(f"`{name}` is not a feature")
        if name not in schema:
            raise ValueError(
                f"`{name}` is not a column of the features output; it has "
                f"{', '.join(f'`{c}`' for c in frame.columns)}"
            )
        dtype = schema[name]
        if not (dtype.is_numeric() or dtype == pl.Boolean):
            raise ValueError(f"`{name}` is not numeric: {dtype}")


def analyze(
    panel: Panel,
    engineered: pl.DataFrame,
    columns: list[str],
    periods_per_year: float,
) -> Analysis:
    """Diagnostics of columns of an engineered frame against the target.

    Args:
        panel: The data, target included.
        engineered: Output of `features` on the panel: the same rows in the
            same order (`walkforward.engineer` checks this).
        columns: Columns of `engineered` to analyse.
        periods_per_year: Periods in a year, for the IC by year.

    Returns:
        The analysis.

    Raises:
        ValueError: If the columns cannot be analysed (`validate_columns`).
    """
    s = panel.schema
    validate_columns(engineered, columns, {s.timestamp, s.asset, s.target})
    x = {name: pl.col(name).cast(pl.Float64) for name in columns}
    frame = engineered.select(
        s.timestamp,
        s.asset,
        *(pl.when(e.is_finite()).then(e).alias(name) for name, e in x.items()),
    ).with_columns(panel.frame.get_column(s.target))
    stats = tuple(_feature(panel, frame, name, periods_per_year) for name in columns)
    pairs = {f"{a}\0{b}": (a, b) for a, b in itertools.combinations(columns, 2)}
    return Analysis(s.target, stats, _pair_correlations(frame, pairs, s.timestamp))


def _pair_correlations(
    frame: pl.DataFrame, pairs: dict[str, tuple[str, str]], timestamp: str
) -> dict[tuple[str, str], float]:
    """Mean per-period Spearman correlation of each pair, over the periods
    where it is defined, as for the IC; NaN where it never is."""
    if not pairs:
        return {}
    means = (
        frame.lazy()
        .group_by(timestamp)
        .agg(
            pl.corr(a, b, method="spearman").fill_nan(None).alias(k)
            for k, (a, b) in pairs.items()
        )
        .select(pl.col(list(pairs)).mean())
        .collect()
        .row(0, named=True)
    )
    return {pairs[k]: float("nan") if v is None else v for k, v in means.items()}


def _estimate(values: pl.Expr) -> list[pl.Expr]:
    """Mean, standard error and count of per-period values, nulls left out.

    The standard error is Newey-West with Bartlett weights over
    `NEWEY_WEST_LAGS` lags, since per-period values of a persistent feature
    are serially correlated and the iid one would understate it.
    """
    v = values.drop_nulls()
    d = v - v.mean()
    n = v.count()
    autocovariances = [
        (1 - k / (NEWEY_WEST_LAGS + 1)) * (d * d.shift(k)).sum() / n
        for k in range(1, NEWEY_WEST_LAGS + 1)
    ]
    variance = (d * d).sum() / n + 2 * pl.sum_horizontal(autocovariances)
    return [v.mean(), (variance.clip(lower_bound=0) / n).sqrt(), n]


def _to_estimate(mean, se, count) -> Estimate:
    nan = float("nan")
    return Estimate(
        nan if mean is None else mean, nan if se is None else se, int(count)
    )


def _feature(
    panel: Panel, frame: pl.DataFrame, name: str, periods_per_year: float
) -> FeatureStats:
    s = panel.schema
    ts, asset, y = s.timestamp, s.asset, pl.col(s.target)
    xc = pl.col(_X)
    q = pl.col(_Q)
    ms = [f"m{k}" for k in range(1, QUANTILES + 1)]
    # Average ranks keep ties in one bucket.
    rank = xc.rank("average").over(ts)
    bucket = ((rank - 0.5) * QUANTILES / xc.count().over(ts)).floor() + 1
    per_period = (
        frame.lazy()
        .select(ts, asset, s.target, pl.col(name).alias(_X))
        .with_columns(
            bucket.clip(1, QUANTILES).cast(pl.Int8).alias(_Q),
            xc.shift(1).over(asset).alias(_PREV),
        )
        .with_columns(q.shift(1).over(asset).alias(_PREV_Q))
        .group_by(ts, maintain_order=True)
        .agg(
            pl.corr(_X, s.target, method="spearman").fill_nan(None).alias("ic"),
            pl.corr(_X, _PREV, method="spearman").fill_nan(None).alias("ac"),
            *(y.filter(q == k).mean().alias(f"m{k}") for k in range(1, QUANTILES + 1)),
            *(
                (q != pl.col(_PREV_Q))
                .fill_null(True)
                .filter(pl.col(_PREV_Q) == k)
                .mean()
                .alias(f"t{k}")
                for k in range(1, QUANTILES + 1)
            ),
        )
        .with_columns(pl.col(ms) * _BP)
        .with_columns((pl.col(ms[-1]) - pl.col(ms[0])).alias("spread"))
        .collect()
    )
    summary = per_period.select(
        *(e.alias(f"ic_{i}") for i, e in enumerate(_estimate(pl.col("ic")))),
        *(
            e.alias(f"{m}_{i}")
            for m in [*ms, "spread"]
            for i, e in enumerate(_estimate(pl.col(m)))
        ),
        pl.col("ac").mean(),
        *(pl.col(f"t{k}").mean() for k in range(1, QUANTILES + 1)),
    ).row(0, named=True)
    nan = float("nan")

    def est(prefix: str) -> Estimate:
        return _to_estimate(*(summary[f"{prefix}_{i}"] for i in range(3)))

    quantile_means = tuple(est(m) for m in ms)
    means = [e.mean for e in quantile_means]
    steps = [b - a for a, b in itertools.pairwise(means)]
    monotone = all(math.isfinite(d) for d in steps) and (
        all(d > 0 for d in steps) or all(d < 0 for d in steps)
    )
    null_share = frame.select(pl.col(name).null_count() / pl.len()).item()
    return FeatureStats(
        name=name,
        ic=est("ic"),
        ic_by_year=_by_year(per_period.get_column("ic"), periods_per_year),
        decay=_decay(panel, frame, name, per_period.filter(pl.col("ic").is_not_null())),
        autocorrelation=nan if summary["ac"] is None else summary["ac"],
        turnover=tuple(
            nan if summary[f"t{k}"] is None else summary[f"t{k}"]
            for k in range(1, QUANTILES + 1)
        ),
        quantile_means=quantile_means,
        spread=est("spread"),
        monotone=monotone,
        null_share=null_share,
    )


def _by_year(ic: pl.Series, periods_per_year: float) -> tuple[float, ...]:
    """Mean IC per block of consecutive periods, as `metrics.performance`
    cuts its years: block k of n holds periods i with i * n // len == k."""
    n = math.floor(ic.len() / periods_per_year)
    if n == 0:
        return ()
    nan = float("nan")
    means = (
        ic.to_frame("ic")
        .lazy()
        .with_columns((pl.int_range(pl.len()) * n // pl.len()).alias("_block"))
        .group_by("_block")
        .agg(pl.col("ic").mean())
        .sort("_block")
        .collect()
        .get_column("ic")
    )
    return tuple(nan if v is None else v for v in means)


def _decay(
    panel: Panel, frame: pl.DataFrame, name: str, periods: pl.DataFrame
) -> dict[int, float]:
    """Mean IC at each horizon over `periods` (those with an IC), less the
    last h - 1 periods of the panel, which have no return h - 1 periods
    after the target."""
    s = panel.schema
    ts = s.timestamp
    stamps = panel.timestamps
    run = Run(
        start=stamps.first(),
        engineered=frame,
        predictions=frame.select(ts, pl.col(name).alias(PREDICTION)),
    )
    profile = checks.ic_profile(panel, run, max(DECAY_HORIZONS)).join(
        periods.select(ts), on=ts, how="semi"
    )
    out = {}
    for h in DECAY_HORIZONS:
        if h - 1 >= stamps.len():
            out[h] = float("nan")  # No period has a return that far ahead.
            continue
        # Timestamps from this one on have no return h - 1 periods ahead.
        cut = stamps[stamps.len() - (h - 1)] if h > 1 else None
        kept = profile if cut is None else profile.filter(pl.col(ts) < cut)
        mean = kept.get_column(str(h)).mean()
        out[h] = float("nan") if mean is None else mean
    return out


def _fmt(value: float, digits: int) -> str:
    return "nan" if not math.isfinite(value) else f"{value:.{digits}f}"


def format_report(analysis: Analysis) -> str:
    """The analysis as text: one block per column, then the correlations.

    Args:
        analysis: Output of `analyze`.

    Returns:
        The report, of fixed size for a given number of columns.
    """
    lines = []
    for f in analysis.features:
        ic = f.ic
        t = ic.mean / ic.se if ic.se and math.isfinite(ic.se) else float("nan")
        if f.ic_by_year:
            years = "  ".join(_fmt(v, 4) for v in f.ic_by_year)
            finite = [v for v in f.ic_by_year if math.isfinite(v)]
            span = (
                f"(min {_fmt(min(finite), 4)}, max {_fmt(max(finite), 4)})"
                if finite
                else ""
            )
            by_year = f"{years}   {span}".rstrip()
        else:
            by_year = "fewer periods than one year"
        decay = " | ".join(f"h={h} {_fmt(v, 4)}" for h, v in f.decay.items())
        turnover = " | ".join(
            f"Q{k} {_fmt(v, 2)}" for k, v in enumerate(f.turnover, start=1)
        )
        quantiles = " | ".join(
            f"Q{k} {_fmt(e.mean, 1)} ± {_fmt(e.se, 1)}"
            for k, e in enumerate(f.quantile_means, start=1)
        )
        shape = "monotone" if f.monotone else "not monotone"
        lines += [
            f.name,
            f"  Rank IC vs {analysis.target}: {_fmt(ic.mean, 4)} ± {_fmt(ic.se, 4)} "
            f"(standard error; t = {_fmt(t, 1)}, {ic.periods:,} timestamps)",
            f"  IC by year: {by_year}",
            f"  IC decay (feature at t against the one-period return h steps "
            f"ahead): {decay}",
            f"  Rank autocorrelation (lag 1): {_fmt(f.autocorrelation, 2)}",
            f"  Quantile turnover (share leaving per step): {turnover}",
            f"  Conditional expectation (quintiles, mean {analysis.target}, bp): {quantiles}",
            f"     spread Q{QUANTILES}-Q1 {_fmt(f.spread.mean, 1)} ± "
            f"{_fmt(f.spread.se, 1)}, {shape}",
            f"  Coverage: {f.null_share:.0%} null",
        ]
    if analysis.correlations:
        pairs = ", ".join(
            f"{a} / {b} {_fmt(v, 2)}" for (a, b), v in analysis.correlations.items()
        )
        lines.append(f"Rank correlation between columns: {pairs}")
    return "\n".join(lines)
