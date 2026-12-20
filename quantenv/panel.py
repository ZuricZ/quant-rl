"""Long-format panels: one row per (timestamp, asset).

A panel is a dense grid: every asset at every timestamp, exactly once, sorted
by timestamp then asset. The generator, scoring and checks rely on this to
line up frames by row position. Nothing here knows where the data came from. A panel from the simulator and
one from real data look the same to the rest of the package. Time slices are
lazy timestamp filters, which polars runs fast on the sorted timestamp column.
"""

import dataclasses
import functools
from collections.abc import Callable
from typing import Any, Self

import polars as pl

# Column of `EvalData.innovation` holding the target's idiosyncratic shock.
INNOVATION = "innovation"


@dataclasses.dataclass(frozen=True)
class Schema:
    """Column roles in a panel.

    Attributes:
        features: Feature columns given to the alpha.
        timestamp: Time column, Date or Datetime. Rows are sorted by it.
        asset: Asset identifier column.
        ret: Return realised at the row's timestamp, from the previous period
            to this one. Known at that time, so the alpha sees it.
        target: Return from this period to the next. Hidden from the alpha
            except as a training label for past rows.
    """

    features: tuple[str, ...]
    timestamp: str = "timestamp"
    asset: str = "asset"
    ret: str = "ret"
    target: str = "fwd_return"


def between(
    frame: pl.DataFrame, timestamp: str, start: Any = None, end: Any = None
) -> pl.DataFrame:
    """Rows with start <= timestamp < end; a missing bound is open.

    Args:
        frame: Frame sorted by `timestamp`.
        timestamp: Time column.
        start: Inclusive lower bound, or None.
        end: Exclusive upper bound, or None.

    Returns:
        The matching rows.
    """
    ts = pl.col(timestamp)
    if start is not None and end is not None:
        condition = ts.is_between(start, end, closed="left")
    elif start is not None:
        condition = ts >= start
    elif end is not None:
        condition = ts < end
    else:
        return frame
    return frame.lazy().filter(condition).collect()


@dataclasses.dataclass(frozen=True)
class Panel:
    """A panel and its schema.

    Attributes:
        frame: All columns, one row per (timestamp, asset), sorted by
            timestamp then asset.
        schema: Column roles.

    Raises:
        ValueError: If the rows are not a dense grid sorted by timestamp then
            asset: a key repeats, keys are out of order, or some asset is
            missing at some timestamp.
    """

    frame: pl.DataFrame
    schema: Schema

    def __post_init__(self) -> None:
        ts, asset = pl.col(self.schema.timestamp), pl.col(self.schema.asset)
        # Keys strictly increasing in (timestamp, asset) order means sorted
        # and unique; then timestamps x assets rows means no gaps.
        increasing, n_timestamps, n_assets = (
            self.frame.lazy()
            .select(
                ((ts > ts.shift(1)) | ((ts == ts.shift(1)) & (asset > asset.shift(1))))
                .slice(1)
                .all()
                .alias("increasing"),
                ts.n_unique().alias("n_timestamps"),
                asset.n_unique().alias("n_assets"),
            )
            .collect()
            .row(0)
        )
        if not increasing:
            raise ValueError(
                "panel rows must be unique and sorted by timestamp then asset"
            )
        if n_timestamps * n_assets != self.frame.height:
            raise ValueError(
                f"panel must have every asset at every timestamp: {n_timestamps} "
                f"timestamps x {n_assets} assets != {self.frame.height} rows"
            )
        ts = self.schema.timestamp
        # Mark the column sorted so timestamp filters take polars' fast path.
        sorted_frame = self.frame.with_columns(pl.col(ts).set_sorted())
        object.__setattr__(self, "frame", sorted_frame)

    @functools.cached_property
    def observable(self) -> pl.DataFrame:
        """Everything except the target: what the alpha sees. Zero-copy."""
        return self.frame.drop(self.schema.target)

    @functools.cached_property
    def timestamps(self) -> pl.Series:
        """Distinct timestamps, ascending."""
        return self.frame.get_column(self.schema.timestamp).unique(maintain_order=True)

    def until(self, cut: Any) -> Self:
        """The rows at or before `cut`."""
        ts = pl.col(self.schema.timestamp)
        return Panel(self.frame.lazy().filter(ts <= cut).collect(), self.schema)

    def with_frame(self, frame: pl.DataFrame) -> Self:
        """The same schema over another frame."""
        return Panel(frame, self.schema)


@dataclasses.dataclass(frozen=True)
class EvalData:
    """What to evaluate an alpha on.

    Attributes:
        panel: The data. Timestamps before `start` are used only for training.
        start: First scored timestamp; None means after the walk-forward's
            first training window.
        suspects: Columns for the column dependence check.
        check_seed: Seed for the checks' random choices: where the
            truncation check cuts and how the column dependence check
            permutes. Agent code must not be able to learn it, or it can
            special-case those choices. None draws a fresh one per score.
        cost: Trading cost per unit of turnover, in return units.
        periods_per_year: Periods in a year, for annualising Sharpe ratios.
        innovation: The idiosyncratic shock in each row's target, the part
            nothing known at the row's timestamp predicts: columns
            `panel.schema.timestamp`, `panel.schema.asset` and `INNOVATION`
            (Float64), one row per panel row, in panel order. Synthetic
            sources only; None when unknown. Never handed to agent code.
        redraw: Called as `redraw(cut, seed)`, the panel with the same keys
            in the same order, the same past and a fresh future: every
            random draw of a timestamp after `cut` is redrawn from `seed`,
            and so are the shocks in the target at `cut` itself, so the
            target at `cut`, and whatever carries it, changes too. What is
            known at or before `cut` is unchanged. Synthetic sources only;
            None when unknown. Never handed to agent code, and `seed` must
            not be learnable by it (derive it like `check_seed`).
        references: Reference signals to measure the predictions against
            (`checks.reference_ics`): one Float column each, named for the
            reference, one row per panel row, in panel order. None when
            there are none. Never handed to agent code.
    """

    panel: Panel
    start: Any = None
    suspects: tuple[str, ...] = ()
    check_seed: int | None = None
    cost: float = 0.0
    periods_per_year: float = 252.0
    innovation: pl.DataFrame | None = None
    redraw: Callable[[Any, int], Panel] | None = None
    references: pl.DataFrame | None = None


def scrambled(panel: Panel, seed: int) -> Panel:
    """The panel with the values of every column but the keys shuffled
    across rows, each column on its own; nulls stay where they are.

    Each column keeps its name, dtype, values and null positions (the
    warm-up gaps of a rolling feature, say), so code that runs on the panel
    runs on this one with the same share of null predictions, but every
    relation between columns and over time is gone: nothing computed on it
    says anything about the original's signal.

    Args:
        panel: The data.
        seed: Seed of the shuffles. Whoever must not undo them must not
            learn it.

    Returns:
        A panel with the same schema, keys and row order.
    """
    s = panel.schema
    keys = {s.timestamp, s.asset}
    shuffled = []
    for i, name in enumerate(panel.frame.columns):
        if name in keys:
            continue
        column = pl.col(name)
        present = column.is_not_null()
        # The k-th non-null row gets the k-th shuffled non-null value. The
        # trailing null keeps the gather valid for an all-null column.
        values = column.drop_nulls().shuffle(seed=(seed + i) % 2**64)
        rank = (present.cum_sum().cast(pl.Int64) - 1).clip(lower_bound=0)
        shuffled.append(
            pl.when(present)
            .then(values.extend_constant(None, 1).gather(rank))
            .alias(name)
        )
    return panel.with_frame(panel.frame.lazy().with_columns(shuffled).collect())
