"""Helpers shared by the simulated markets' generators.

Seeding, the AR(1) and noise building blocks, the (timestamp, asset) keys, the
splice that `redraw` uses, the life of a real feature's weight, and the ranges
every market's task variation draws from.
"""

import dataclasses
import datetime as dt
import hashlib
import math
from typing import Any

import numpy as np
import polars as pl

from quantenv.panel import Schema

# What task variation draws from. Bars stay daily: see spec, Decision 26.
ASSETS = (100, 150, 200, 250)
VISIBLE = (1_500, 2_000, 2_500, 3_000)
COST_BP = (1.0, 3.0)  # Range; tasks asking for low turnover pay more.
START_YEARS = (1995, 2015)  # Inclusive range.

# How a real feature's weight evolves over time (see `Life`).
LIFE_KINDS = ("steady", "decay", "death", "birth")


def hash_int(n_bytes: int, *parts: object) -> int:
    """An integer hashed from `parts`, NUL-separated.

    Args:
        n_bytes: Number of bytes of the SHA-256 digest to use.
        *parts: Values to hash, each by its `str`.

    Returns:
        The leading `n_bytes` bytes of the digest, as a big-endian integer.
    """
    text = "\0".join(str(p) for p in parts)
    return int.from_bytes(hashlib.sha256(text.encode()).digest()[:n_bytes], "big")


def spearman_to_pearson(rho_s: float) -> float:
    """Pearson correlation of a bivariate normal with a given Spearman one."""
    return 2.0 * math.sin(math.pi * rho_s / 6.0)


def unit_noise(
    rng: np.random.Generator, df: float | None, shape: tuple[int, int]
) -> np.ndarray:
    """Unit-variance noise: Student t with `df` degrees of freedom, or normal."""
    if df is None:
        return rng.standard_normal(shape)
    return rng.standard_t(df, shape) / math.sqrt(df / (df - 2.0))


def ar1(value: pl.Expr, phi: float, first: pl.Expr) -> pl.Expr:
    """A unit-variance AR(1) process driven by unit-variance shocks `value`.

    x_t = phi x_{t-1} + sqrt(1 - phi^2) e_t, started from its stationary
    distribution. Written as an exponentially weighted mean, which polars
    computes in one pass; group with `.over` for one process per asset.
    """
    if phi == 0.0:
        return value
    alpha = 1.0 - phi
    stationary = math.sqrt(1.0 - phi**2)
    shocks = pl.when(first).then(value * (alpha / stationary)).otherwise(value)
    return shocks.ewm_mean(alpha=alpha, adjust=False) * (stationary / alpha)


def columns(names: list[str], draws: np.ndarray) -> list[pl.Series]:
    """One Series per row of `draws`, named by `names`."""
    return [pl.Series(name, row) for name, row in zip(names, draws)]


def keys(
    schema: Schema,
    start: dt.datetime,
    bar: dt.timedelta | None,
    n_assets: int,
    offset: int,
    n_periods: int,
) -> pl.DataFrame:
    """The (timestamp, asset) columns, timestamp-major and sorted.

    Args:
        schema: Names the timestamp and asset columns.
        start: The first timestamp (a business day for daily bars).
        bar: The bar length, or None for daily bars.
        n_assets: Number of assets.
        offset: Index of the first period to build, counted from `start`.
        n_periods: Number of periods to build.

    Returns:
        One row per period and asset.
    """
    period = pl.int_range(offset, offset + n_periods)
    if bar is None:
        stamp = pl.lit(start.date()).dt.add_business_days(period)
    else:
        stamp = pl.lit(start) + period * pl.lit(bar)
    asset_names = [f"A{i:03d}" for i in range(n_assets)]
    assets = pl.DataFrame(
        {schema.asset: pl.Series(asset_names, dtype=pl.Enum(asset_names))}
    )
    return pl.select(stamp.alias(schema.timestamp)).join(
        assets, how="cross", maintain_order="left_right"
    )


def start(rng: np.random.Generator) -> dt.datetime:
    """A start date in `START_YEARS`, moved on to a Monday (daily bars start
    on a business day)."""
    year = int(rng.integers(START_YEARS[0], START_YEARS[1] + 1))
    day = dt.datetime(year, 1, 1) + dt.timedelta(days=int(rng.integers(0, 330)))
    return day + dt.timedelta(days=(7 - day.weekday()) % 7)


@dataclasses.dataclass(frozen=True)
class Life:
    """How a real feature's weight changes over time, apart from its drift.

    Periods count from the first visible period.

    Attributes:
        kind: One of `LIFE_KINDS`: "steady", "decay" (the weight times
            floor + (1 - floor) exp(-t / tau)), "death" (0 from period `at`)
            or "birth" (0 before period `at`).
        tau: The decay's time constant in periods; else 0.
        at: The period of a death or birth; else 0.
        floor: The level a decay closes on: 0 for one that goes on to 0, else
            the share of the weight it keeps for good.
    """

    kind: str
    tau: float = 0.0
    at: int = 0
    floor: float = 0.0

    def multiplier(self, period: int) -> float:
        """The weight's multiplier at `period` apart from drift: d(t) l(t) of
        `weight_path`.

        Args:
            period: The period, counted from the first visible one.

        Returns:
            The decay at `period`, 0 once dead or before birth, else 1.
        """
        if self.kind == "decay":
            return self.floor + (1.0 - self.floor) * math.exp(-period / self.tau)
        if self.kind == "death":
            return float(period < self.at)
        if self.kind == "birth":
            return float(period >= self.at)
        return 1.0


def weight_path(
    life: Life,
    drift_shock: pl.Expr,
    period: pl.Expr,
    timestamp: str,
    drift_sd: float,
    drift_persistence: float,
) -> pl.Expr:
    """A real feature's weight multiplier m(t) per period.

    m(t) = a(t) d(t) l(t), with t the period's index from the first visible
    period: the drift a(t) = 1 + drift_sd * u(t), u a unit-variance AR(1)
    over periods with coefficient `drift_persistence`; the decay d(t) =
    floor + (1 - floor) exp(-t / tau) (`Life.floor`, 0 unless the decay
    levels off); and the life l(t), 0 from a death's period or before a
    birth's, else 1. Evaluated on the per-period frame, which holds the
    timestamp, the drift shocks and the period index.

    Args:
        life: Its life.
        drift_shock: The unit-variance shocks driving its drift.
        period: The period's index from the first visible period.
        timestamp: The timestamp column's name.
        drift_sd: Standard deviation of the relative weight drift.
        drift_persistence: AR(1) coefficient of the drift.

    Returns:
        The multiplier as a polars expression.
    """
    out = pl.lit(1.0)
    if drift_sd > 0:
        first = pl.col(timestamp) == pl.col(timestamp).first()
        u = ar1(drift_shock, drift_persistence, first)
        out = 1.0 + drift_sd * u
    if life.kind == "decay":
        decay = (-period.cast(pl.Float64) / life.tau).exp()
        if life.floor:
            decay = life.floor + (1.0 - life.floor) * decay
        out = out * decay
    elif life.kind == "death":
        out = out * (period < life.at).cast(pl.Float64)
    elif life.kind == "birth":
        out = out * (period >= life.at).cast(pl.Float64)
    return out


def draw_life(
    n_visible: int,
    decay_prob: float,
    death_prob: float,
    birth_prob: float,
    decay_loss: tuple[float, float],
    event_range: tuple[float, float],
    u: list[float],
    levels_off: bool = False,
) -> Life:
    """A real feature's weight path apart from drift, from two uniform draws.

    Args:
        n_visible: Number of visible periods.
        decay_prob: Chance of a decay.
        death_prob: Chance of a death.
        birth_prob: Chance of a birth.
        decay_loss: Range of the share of its weight a decay loses.
        event_range: Range of a death or birth's period, as shares of
            `n_visible`.
        u: Uniform draws: the kind, then its time.
        levels_off: How a decay loses its share L. False: by the end of the
            visible period, exp(-t / tau) = 1 - L at t = `n_visible`, and on
            towards 0 after. True: it levels off at 1 - L, m(t) = 1 - L (1 -
            exp(-3 t / n_visible)), so it loses 95% of L within the visible
            period and keeps 1 - L for good.

    Returns:
        The life, its decay time or event period scaled to the visible period.
    """
    n = n_visible
    if u[0] < decay_prob:
        lo, hi = decay_loss
        loss = lo + u[1] * (hi - lo)
        if levels_off:
            return Life("decay", tau=n / 3, floor=1.0 - loss)
        return Life("decay", tau=-n / math.log(1.0 - loss))
    lo, hi = event_range
    at = math.ceil(n * (lo + u[1] * (hi - lo)))
    at = min(at, math.floor(n * hi))
    if u[0] < decay_prob + death_prob:
        return Life("death", at=at)
    if u[0] < decay_prob + death_prob + birth_prob:
        return Life("birth", at=at)
    return Life("steady")


def splice(
    kept: pl.DataFrame,
    fresh: pl.DataFrame,
    keys: tuple[str, ...],
    cut: Any,
    at_cut: set[str],
) -> pl.DataFrame:
    """Draws from `kept` up to `cut` and from `fresh` after it.

    Args:
        kept: Draws with key columns `keys`, the timestamp first.
        fresh: Draws with the same columns, keys and row order.
        keys: Key columns, taken from `kept`.
        cut: Last timestamp whose draws are kept.
        at_cut: Columns whose draws at `cut` are fresh too.

    Returns:
        The spliced draws, with the columns and rows of `kept`.
    """
    ts = pl.col(keys[0])
    drawn = [name for name in kept.columns if name not in keys]
    suffix = "_fresh"
    new = fresh.select(pl.col(drawn).name.suffix(suffix))
    return (
        pl.concat([kept, new], how="horizontal")
        .lazy()
        .select(
            *keys,
            *(
                pl.when(ts >= cut if name in at_cut else ts > cut)
                .then(pl.col(name + suffix))
                .otherwise(pl.col(name))
                .alias(name)
                for name in drawn
            ),
        )
        .collect()
    )
