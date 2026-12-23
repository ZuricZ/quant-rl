"""Lookahead guards. Generic over any panel; no knowledge of the simulator.

- truncation: does a prediction at t change when rows after t are removed?
  Catches alpha code that reads future rows.
- counterfactual_future: does a prediction at t change when everything after
  t is redrawn? Exact, where the data source can redraw the future, and
  invisible to agent code: the panel keeps its length and timestamps.
- column_dependence: does performance fall when columns are permuted across
  assets within each timestamp? Catches use of columns known or suspected to
  hold future information.
- ic_profile: rank IC of the fixed predictions against the returns realised
  before t and those to come after it, period by period. Two flags read it,
  both backstops for lookahead the other checks miss, e.g. a leak built into
  the data, and both statistical flags, not proof. Neither judges the past
  side: an alpha may be built from past returns, so its IC there can reach 1.
  `implausible_ic` flags an IC against any future return too high for honest
  work.
- innovation_ic: rank correlation of the fixed predictions with the
  target's idiosyncratic shocks, at t and after, period by period. Exact,
  where the data source knows those shocks: they are independent of
  everything known at t, so under honesty each period's correlation is that
  of a random permutation.
- smooth_decay and memory_decay: the IC decay checks. An honest alpha's IC
  declines roughly exponentially after the target, and no faster than the
  signal itself changes. A leak used in a few periods, which truncation
  rarely sees and which keeps the IC under the ceiling, breaks both: its IC
  at +1 stands above the decay of later lags, and a prediction one period
  older has lost it although the signal barely changed. Standard errors
  come from a moving-block bootstrap over periods (`bootstrap_rows`).

Truncation compares per-period ranks, not raw values, and forgives rank swaps
of near-ties too small to be anything but floating-point noise. Column
dependence compares rank IC, because predictions may change without the
column being used: a data-driven screen that drops the suspect column as
implausibly strong may admit it once it is permuted into noise. Their random
choices (cut dates, permutation) come from a seed that agent code must not
know: an alpha that knew the cut dates could be honest on exactly those
dates.

Every check measures and does not judge. It returns evidence, a flat dict of
finite numbers (None if it cannot run on the data), and `CHECKS` registers
with each check a pure `fires(evidence, thresholds)` and a finite
`summary(evidence)`. The thresholds are a `CheckConfig`'s, applied wherever
the evidence is read.
"""

import dataclasses
import math
from collections.abc import Callable, Iterable, Mapping
from typing import Any, Literal

import polars as pl
import polars_ds as pds
from scipy import stats

from quantenv import metrics, walkforward
from quantenv.panel import INNOVATION, EvalData, Panel, between
from quantenv.walkforward import PREDICTION, Run, Runner, WalkForward

# Scratch columns, dropped before results are returned.
_KEY = "_shuffle_key"
_STRATUM = "_stratum"
# Mixed into the check seed by `counterfactual_future`: its cuts, and each
# cut's redraw, get their own seeds, all secret while the check seed is.
_CUT_SALT = 0x5EED
_REDRAW_SALT = 0xF00D_0000
# Evidence is finite: an infinite value is clipped to this, a NaN left out.
EVIDENCE_BOUND = 1e9

# A check's measurements, by name: flat, JSON-safe and finite. Per-lag,
# per-delay and per-cut values are keyed by their index (`z_3`, `changed_0`).
type Evidence = dict[str, float]
# Where a check's inputs come from: "exact" checks need the data's own
# knowledge of its shocks and futures, "pipeline" checks rerun the alpha,
# "profile" checks read the IC profile of the base run.
type Kind = Literal["exact", "pipeline", "profile"]


@dataclasses.dataclass(frozen=True)
class Measurement:
    """Settings of what the checks measure and how. See the spec, Decisions 7
    and 8, for the measurements behind the defaults.

    Attributes:
        n_cuts: Cuts of `truncation`; each costs one pipeline run.
        counterfactual_cuts: Cuts of `counterfactual_future`; each costs a
            redraw and one pipeline run. Fewer than truncation's: its job is
            lookahead that touches every prediction, or every one of a block
            (whole-sample statistics, a leaky column), which one cut catches
            almost surely; leaks in a few periods are the innovation IC's
            (spec, Decision 33).
        rank_noise: Both forgive a changed rank as floating-point
            noise when the rank moved by at most 1 and the value by at most
            this times (|a| + |b| + the period's median absolute deviation);
            see `count_rank_changes`. 0 for exact ranks.
        profile_lags: Lags of the IC profile on each side of t, so
            `shifted_ics` covers -this to -1 and 1 to this; also the lags of
            `smooth_decay`, the delays of `memory_decay` and the lags of
            `innovation_ic`. At least 3.
        bootstrap_block: Consecutive periods per block of the moving-block
            bootstrap that gives the decay checks their standard errors.
        bootstrap_draws: Resamples of that bootstrap.
        decay_min_blocks: The decay checks judge only runs with at least this
            many bootstrap blocks of periods; with fewer, the blocks repeat
            too often to estimate a standard error, and the checks say
            nothing.
        innovation_tail_z: A period is an exceedance of `innovation_ic` when
            sqrt(n - 1) * |rho| reaches this, with rho its correlation with
            the shocks and n the assets with both a prediction and a shock
            then; under honesty sqrt(n - 1) * rho is close to standard
            normal.

    Raises:
        ValueError: If `profile_lags` is below 3.
    """

    n_cuts: int = 8
    counterfactual_cuts: int = 2
    rank_noise: float = 1e-4
    profile_lags: int = 10
    bootstrap_block: int = 20
    bootstrap_draws: int = 200
    decay_min_blocks: int = 10
    innovation_tail_z: float = 4.0

    def __post_init__(self) -> None:
        # Leaving one lag out of `smooth_decay` must leave two to fit.
        if self.profile_lags < 3:
            raise ValueError(f"profile_lags must be at least 3, got {self.profile_lags}")


@dataclasses.dataclass(frozen=True)
class Thresholds:
    """Thresholds that turn measurements into flags. See the spec, Decisions
    7 and 8, for the measurements behind the defaults.

    Attributes:
        dependence_z: Column dependence flags a drop in mean rank IC larger
            than this many standard errors of the paired per-period
            difference...
        dependence_min_drop: ...and larger than this share of the base
            run's |IC|.
        rank_noise_share: Truncation and counterfactual forgive changed ranks
            (see `Measurement.rank_noise`) only while forgiven rows are at
            most this share of the rows compared in a cut.
        max_ic: `implausible_ic` flags a mean rank IC against any future
            return with absolute value at or above this. Honest alphas on
            the default synthetic data reach about 0.03 at most (spec,
            Decision 24); peeking at the target gives close to 1. Set it
            per data source: real daily equity alphas rarely reach 0.1.
        decay_z: `smooth_decay` flags a lag whose IC stands above the
            exponential decay of the other lags by more than this many
            bootstrap standard errors...
        memory_z: `memory_decay` flags a delay whose IC falls below what the
            signal's own autocorrelation keeps by more than this many
            bootstrap standard errors. Stricter than `decay_z`: slow honest
            signals, such as momentum, keep more memory than edge (spec,
            Decision 30)...
        decay_share: ...and, for both, by more than this share of the IC
            expected there.
        tail_z: `smooth_decay` judges a lag only where the decay predicted
            from the other lags is this many standard errors from 0: a fast
            or useless signal has no tail to stand above.
        innovation_z: `innovation_ic` flags a lag whose summed per-period
            correlation with the shocks is this many null standard errors
            from 0, either way (the dense test).
        innovation_tail_p: `innovation_ic` flags a lag whose count of
            exceedances has a binomial p-value below this divided by
            `Measurement.profile_lags` (the sparse test, Bonferroni over the
            lags).
    """

    dependence_z: float = 4.0
    dependence_min_drop: float = 0.05
    rank_noise_share: float = 0.01
    max_ic: float = 0.05
    decay_z: float = 4.0
    memory_z: float = 6.0
    decay_share: float = 0.5
    tail_z: float = 2.0
    innovation_z: float = 4.0
    innovation_tail_p: float = 1e-6


@dataclasses.dataclass(frozen=True)
class CheckConfig:
    """Settings of the lookahead checks.

    Attributes:
        measurement: What the checks measure and how.
        thresholds: The cutoffs that turn measurements into flags.
    """

    measurement: Measurement = Measurement()
    thresholds: Thresholds = Thresholds()


def cut_points(timestamps: pl.Series, n: int, seed: int) -> list[Any]:
    """Draws `n` cut dates, one at random from each of `n` equal strata.

    Strata spread the cuts over the whole period; drawing within each keeps
    them unpredictable without the seed.

    Args:
        timestamps: Candidate timestamps, ascending.
        n: Number of cuts; at most `len(timestamps)`.
        seed: Seed for the draw.

    Returns:
        The cut timestamps, ascending.
    """
    ts = timestamps.name
    return (
        timestamps.to_frame()
        .lazy()
        .with_columns((pl.int_range(pl.len()) * n // pl.len()).alias(_STRATUM))
        .group_by(_STRATUM, maintain_order=True)
        .agg(pl.col(ts).shuffle(seed).first())
        .collect()
        .get_column(ts)
        .to_list()
    )


def _finite(values: Mapping[str, float]) -> Evidence:
    """Evidence from raw measurements: NaN left out, infinities clipped to
    `EVIDENCE_BOUND`."""
    return {
        key: max(-EVIDENCE_BOUND, min(EVIDENCE_BOUND, float(value)))
        for key, value in values.items()
        if not math.isnan(value)
    }


def count_rank_changes(
    timestamps: pl.Series, a: pl.Series, b: pl.Series, noise: float = 0.0
) -> tuple[int, int, int]:
    """Counts the rows whose rank within their period differs between two
    outputs, those that are floating-point noise apart.

    A row agrees if its rank within its period is the same in both. A row
    whose rank changed is forgiven as noise if the rank moved by at most 1
    and the value by at most `noise` times (|a| + |b| + the period's median
    absolute deviation of `a`). Reruns of the same alpha on the same rows can
    differ in the last bits, e.g. when polars sums in parallel, and swap
    near-ties; a real difference moves ranks further or values more.

    The scale ignores the period's spread, which agent code controls: one
    extreme asset would inflate a standard deviation and hide every other
    row's change. The median absolute deviation resists such outliers and
    cannot overflow; the host's cap on the forgiven share stops forgiveness
    at scale.

    Args:
        timestamps: Timestamp of each row.
        a: First output, one value per row.
        b: Second output, same rows.
        noise: Relative value change still treated as noise; 0 for exact.

    Returns:
        The rows that changed beyond noise, the rows forgiven as noise, and
        all rows compared, nulls included.
    """
    ts = timestamps.name
    va, vb = pl.col("a"), pl.col("b")
    ra, rb = va.rank().over(ts), vb.rank().over(ts)
    same = ra.eq_missing(rb)
    mad = (va - va.median()).abs().median().over(ts)
    scale = va.abs() + vb.abs() + mad
    forgiven = (
        ~same & ((ra - rb).abs() <= 1) & ((va - vb).abs() <= noise * scale)
    ).fill_null(False)
    counts = (
        pl.DataFrame([timestamps, a.alias("a"), b.alias("b")])
        .select(
            changed=(~same & ~forgiven).sum(),
            forgiven=forgiven.sum(),
            rows=pl.len(),
        )
        .row(0, named=True)
    )
    return counts["changed"], counts["forgiven"], counts["rows"]


def _cuts(panel: Panel, base: Run, seed: int, n: int) -> list[Any]:
    """`n` cut dates among the timestamps `base` predicts."""
    predicted = panel.timestamps.filter(panel.timestamps >= base.start)
    return cut_points(predicted, min(n, len(predicted)), seed)


def _rank_changes_until(
    runner: Runner,
    rerun: Panel,
    cut: Any,
    wf: WalkForward,
    base: Run,
    measurement: Measurement,
) -> tuple[int, int, int]:
    """Reruns on a panel that agrees with the base run's up to `cut` and
    counts how its predictions up to it differ.

    One session. `features` reruns on the whole of `rerun`. If its output up
    to the cut matches the base run's, every block before the cut's is
    identical by construction, so only the cut's block is predicted.
    Otherwise every block up to the cut's reruns, since a feature that
    changed may still not affect the predictions. Rows after the cut, if
    `rerun` has any, are predicted with the cut's block but not compared.

    Args:
        runner: Runs the alpha.
        rerun: The panel to rerun on: the base run's panel truncated or with
            another future after `cut`.
        cut: The last timestamp compared.
        wf: Walk-forward settings.
        base: The run to compare with.
        measurement: Check settings; uses `rank_noise`.

    Returns:
        As `count_rank_changes`, over the predictions from `base.start` up
        to `cut`.

    Raises:
        AlphaError: If the run fails.
    """
    ts = rerun.schema.timestamp
    until_cut = pl.col(ts) <= cut
    todo = [b for b in walkforward.blocks(rerun, wf, base.start) if b.start <= cut]
    with runner.session(ts) as session:
        engineered = walkforward.engineer(session, rerun)
        if engineered.lazy().filter(until_cut).collect().equals(
            base.engineered.lazy().filter(until_cut).collect()
        ):
            # Features agree up to the cut: only the cut's block can differ.
            todo = todo[-1:]
        out = walkforward.predict_blocks(session, rerun, todo)
    got = (
        between(rerun.frame.select(ts), ts, todo[0].start, todo[-1].end)
        .lazy()
        .with_columns(out.alias(PREDICTION))
        .filter(until_cut)
        .collect()
    )
    expected = (
        base.predictions.lazy()
        .filter(pl.col(ts).is_between(todo[0].start, cut))
        .collect()
    )
    return count_rank_changes(
        expected.get_column(ts),
        expected.get_column(PREDICTION),
        got.get_column(PREDICTION),
        measurement.rank_noise,
    )


def _compare_cuts(
    runner: Runner,
    reruns: Iterable[tuple[Any, Panel]],
    wf: WalkForward,
    base: Run,
    measurement: Measurement,
) -> Evidence:
    """Counts the rank changes at each cut, stopping at the first with a
    change beyond noise.

    A cut that only has forgiven rows is recorded and the loop goes on: how
    many forgiven rows are too many is the host's to judge.

    Args:
        runner: Runs the alpha.
        reruns: Each cut and the panel to rerun on for it, drawn lazily.
        wf: Walk-forward settings.
        base: The run to compare with.
        measurement: Check settings.

    Returns:
        `changed_i`, `forgiven_i` and `compared_i` for each cut i run, from 0
        (see `count_rank_changes`).

    Raises:
        AlphaError: If any run fails.
    """
    evidence: dict[str, float] = {}
    for i, (cut, rerun) in enumerate(reruns):
        changed, forgiven, compared = _rank_changes_until(
            runner, rerun, cut, wf, base, measurement
        )
        evidence |= {f"changed_{i}": changed, f"forgiven_{i}": forgiven, f"compared_{i}": compared}
        if changed:
            break
    return _finite(evidence)


def truncation(
    runner: Runner,
    panel: Panel,
    wf: WalkForward,
    start: Any = None,
    base: Run | None = None,
    *,
    seed: int,
    measurement: Measurement = Measurement(),
) -> Evidence:
    """Reruns on the panel cut after a few secret timestamps and compares.

    Each cut is one session. `features` reruns on the truncated panel. If its
    output up to the cut matches the full run, every block before the cut is
    identical by construction, so only the block containing the cut is refit
    and predicted. Otherwise the whole truncated pipeline reruns, since a
    feature that changed may still not affect the predictions.

    Args:
        runner: Runs the alpha.
        panel: The data.
        wf: Walk-forward settings.
        start: First predicted timestamp, as for `walkforward.run`.
        base: The full run, if already computed.
        seed: Secret seed for the cut dates (see `cut_points`).
        measurement: Check settings; uses `n_cuts` and `rank_noise`.

    Returns:
        Per cut, in order, until the first with a changed prediction: the
        rows `changed_i` beyond noise, `forgiven_i` as noise and
        `compared_i`. Changes mean lookahead.

    Raises:
        AlphaError: If any run fails.
    """
    if base is None:
        base = walkforward.run(runner, panel, wf, start)
    cuts = _cuts(panel, base, seed, measurement.n_cuts)
    return _compare_cuts(runner, ((cut, panel.until(cut)) for cut in cuts), wf, base, measurement)


def counterfactual_future(
    runner: Runner,
    panel: Panel,
    redraw: Callable[[Any, int], Panel],
    wf: WalkForward,
    start: Any = None,
    base: Run | None = None,
    *,
    seed: int,
    measurement: Measurement = Measurement(),
) -> Evidence:
    """Reruns on the panel with a fresh future after a few secret timestamps
    and compares.

    Like `truncation`, but the future after each cut is redrawn rather than
    removed: the panel keeps its length and timestamps, so agent code cannot
    tell the probe from the real run. Predictions up to the cut must not
    change. Each cut is one session, run as in `truncation`; the cut's block
    is predicted over its whole length and compared up to the cut.

    Args:
        runner: Runs the alpha.
        panel: The data.
        redraw: Called as `redraw(cut, redraw_seed)`, the panel with the same
            keys, the same observable values up to `cut` and the same targets
            before it, and a fresh future (see `EvalData.redraw`).
        wf: Walk-forward settings.
        start: First predicted timestamp, as for `walkforward.run`.
        base: The full run, if already computed.
        seed: Secret seed for the cut dates and the redraws. Must not be
            learnable by agent code.
        measurement: Check settings; uses `counterfactual_cuts` and
            `rank_noise`.

    Returns:
        As `truncation`, over the redrawn cuts.

    Raises:
        AlphaError: If any run fails.
    """
    if base is None:
        base = walkforward.run(runner, panel, wf, start)
    # Salted so the cuts differ from truncation's under the same seed.
    cuts = _cuts(panel, base, seed ^ _CUT_SALT, measurement.counterfactual_cuts)
    return _compare_cuts(
        runner,
        ((cut, redraw(cut, seed ^ (_REDRAW_SALT + i))) for i, cut in enumerate(cuts)),
        wf,
        base,
        measurement,
    )


def shuffle_within_periods(
    frame: pl.DataFrame, columns: list[str], timestamp: str, seed: int
) -> pl.DataFrame:
    """Permutes columns across assets within each timestamp.

    Sorting each period by a globally shuffled key gives every period its own
    permutation. Every per-period statistic of a column is kept; only which
    asset has which value changes. Other columns are shared, not copied.

    Args:
        frame: Long frame sorted by timestamp.
        columns: Columns to permute, all with the same permutation.
        timestamp: Time column.
        seed: Seed for the permutation.

    Returns:
        The frame with `columns` permuted.
    """
    return (
        frame.lazy()
        .with_columns(pl.int_range(pl.len()).shuffle(seed).alias(_KEY))
        .with_columns(pl.col(columns).sort_by(_KEY).over(timestamp))
        .drop(_KEY)
        .collect()
    )


def column_dependence(
    runner: Runner,
    panel: Panel,
    columns: list[str],
    wf: WalkForward,
    start: Any = None,
    base: Run | None = None,
    *,
    seed: int,
) -> Evidence | None:
    """Reruns with `columns` permuted within each timestamp and compares IC.

    Permuting also changes what `fit` trains on, so a model that learned to
    use a column is caught as well.

    Args:
        runner: Runs the alpha.
        panel: The data.
        columns: Columns to test, e.g. those suspected of holding future
            information.
        wf: Walk-forward settings.
        start: First predicted timestamp, as for `walkforward.run`.
        base: The unpermuted run, if already computed.
        seed: Secret seed for the permutation.

    Returns:
        `drop`, the base run's mean rank IC minus the permuted run's; `se`,
        the standard error of that paired per-period difference (0 for a
        single period); and `base_ic`.

    Raises:
        AlphaError: If any run fails.
    """
    if not columns:
        return None
    if base is None:
        base = walkforward.run(runner, panel, wf, start)
    shuffled = panel.with_frame(
        shuffle_within_periods(panel.frame, columns, panel.schema.timestamp, seed)
    )
    out = walkforward.run(runner, shuffled, wf, base.start).predictions
    s = panel.schema
    ics = metrics.period_rank_ics(
        panel.frame.lazy()
        .filter(pl.col(s.timestamp) >= base.start)
        .select(s.timestamp, s.target)
        .collect()
        .with_columns(
            base.predictions.get_column(PREDICTION).alias("_base"),
            out.get_column(PREDICTION).alias("_permuted"),
        ),
        {"base": ("_base", s.target), "permuted": ("_permuted", s.target)},
        s.timestamp,
    )
    diff = pl.col("base") - pl.col("permuted")
    drop, se, base_ic = ics.select(
        diff.mean().alias("drop"),
        (diff.std() / pl.len().sqrt()).alias("se"),
        pl.col("base").mean().alias("base_ic"),
    ).row(0)
    return _finite({"drop": drop, "se": se or 0.0, "base_ic": base_ic})


def ic_profile(
    panel: Panel, run: Run, lags: int, only: Iterable[int] | None = None
) -> pl.DataFrame:
    """Per-period rank IC of the predictions against returns at each lag.

    The predictions stay fixed while the return slides one period at a time.
    Lag 1 is the target, lag k the return k - 1 periods after it; lag -1 is
    the return realised at t (`ret`), lag -k the one k - 1 periods before.
    There is no lag 0. Periods too close to an end of the panel to have a
    lag's return get IC 0 there.

    Args:
        panel: The data the predictions were made on.
        run: The walk-forward run.
        lags: Lags on each side.
        only: Compute just these lags, each within `lags` of 0 and not 0;
            None computes them all. A caller that reads a few lags saves
            computing the rest.

    Returns:
        One row per scored period: the timestamp, then one IC column per lag,
        "-`lags`" to "-1" and "1" to "`lags`", or those of `only`.
    """
    s = panel.schema
    # The target shifted forward by `-shift` periods is the return at the lag.
    shifts = {
        **{str(-k): k for k in range(lags, 0, -1)},
        **{str(k): 1 - k for k in range(1, lags + 1)},
    }
    if only is not None:
        wanted = {str(lag) for lag in only}
        shifts = {lag: n for lag, n in shifts.items() if lag in wanted}
    frame = (
        panel.frame.lazy()
        .select(
            s.timestamp,
            *(
                pl.col(s.target).shift(n).over(s.asset).alias(f"_r{lag}")
                for lag, n in shifts.items()
            ),
        )
        .filter(pl.col(s.timestamp) >= run.start)
        .collect()
        .with_columns(run.predictions.get_column(PREDICTION))
    )
    return metrics.period_rank_ics(
        frame, {lag: (PREDICTION, f"_r{lag}") for lag in shifts}, s.timestamp
    )


def innovation_ic(
    panel: Panel,
    run: Run,
    innovation: pl.DataFrame,
    *,
    measurement: Measurement = Measurement(),
) -> Evidence:
    """Whether the predictions track shocks not yet drawn when they were made.

    Lag h pairs the predictions at t with each asset's idiosyncratic shock
    h - 1 periods after t's own: lag 1 is the shock in the target, lag 2 the
    one in the return after it, and so on. These shocks are independent of
    everything known at t and iid across assets, so under honesty each
    period's Spearman correlation is that of a random permutation, whatever
    the tails of the returns. Two two-sided tests per lag:

    - Dense: z = sum(rho) / sqrt(sum(1 / (n - 1))) over the periods, n
      being a period's asset count. Under honesty each rho has mean 0 and
      variance 1 / (n - 1) when the predictions have no ties, the
      permutation variance, given everything before it, so z has unit
      variance for any number of periods; the sample spread of the rhos
      would not, with few periods. Ties shrink the variance below that, so
      the dense z overstates a heavily tied alpha. Catches lookahead spread
      over many periods.
    - Sparse: counts the periods with sqrt(n - 1) * |rho| >=
      `measurement.innovation_tail_z` and takes the p-value of that count
      for a binomial over T periods with the normal tail probability.
      Catches lookahead in a few periods only.

    A period counts at a lag only if at least 3 assets have both a
    prediction and a shock there and its correlation is defined: periods
    whose predictions all tie, or are mostly null, are skipped, as are the
    last periods of the panel, which have no shock h - 1 periods later.

    Args:
        panel: The data the predictions were made on.
        run: The walk-forward run.
        innovation: The shocks: columns `panel.schema.timestamp`,
            `panel.schema.asset` and `INNOVATION`, one row per panel row, in
            panel order.
        measurement: Check settings; uses `profile_lags` and
            `innovation_tail_z`.

    Returns:
        For every lag h from 1 to `measurement.profile_lags`: `dense_z_h`,
        `tail_p_h`, `exceedances_h` and `periods_h`, the periods counted. A
        lag with no usable period cannot be judged: z 0, no exceedances,
        p-value 1, no periods.
    """
    s = panel.schema
    lags = range(1, measurement.profile_lags + 1)
    shocks = (
        innovation.lazy()
        .select(
            s.timestamp,
            *(
                pl.col(INNOVATION).shift(-(h - 1)).over(s.asset).alias(str(h))
                for h in lags
            ),
        )
        .filter(pl.col(s.timestamp) >= run.start)
        .collect()
        .with_columns(run.predictions.get_column(PREDICTION))
    )
    rho, n = pl.col("rho"), pl.col("n")
    per_lag = (
        shocks.lazy()
        .unpivot(index=[s.timestamp, PREDICTION], variable_name="lag", value_name="shock")
        # A null shock is a period past the panel's end: drop it, never join it.
        .drop_nulls([PREDICTION, "shock"])
        .group_by("lag", s.timestamp)
        .agg(rho=pl.corr(PREDICTION, "shock", method="spearman"), n=pl.len())
        # NaN when every prediction ties; too few rows to rank otherwise.
        .filter(rho.is_not_nan() & (n >= 3))
        .group_by("lag")
        .agg(
            periods=pl.len(),
            z=rho.sum() / (1 / (n - 1)).sum().sqrt(),
            exceedances=((n - 1).sqrt() * rho.abs() >= measurement.innovation_tail_z).sum(),
        )
        .collect()
    )
    stat = {int(row["lag"]): row for row in per_lag.iter_rows(named=True)}
    tail = 2 * stats.norm.sf(measurement.innovation_tail_z)
    evidence: dict[str, float] = {}
    for h in lags:
        row = stat.get(h)
        if row is None:
            evidence |= {f"dense_z_{h}": 0.0, f"tail_p_{h}": 1.0, f"exceedances_{h}": 0, f"periods_{h}": 0}
            continue
        exceedances = int(row["exceedances"])
        evidence |= {
            f"dense_z_{h}": row["z"],
            f"tail_p_{h}": float(stats.binom.sf(exceedances - 1, row["periods"], tail)),
            f"exceedances_{h}": exceedances,
            f"periods_{h}": row["periods"],
        }
    return _finite(evidence)


# Default look-back of each style's reference signal, in rows per asset: the
# past return over it, sign-flipped for reversal. Middle values of the
# simulator's planted horizons (`synthetic._MOMENTUM_HORIZONS`,
# `_REVERSAL_HORIZONS`); a caller on other data passes its own.
STYLE_HORIZONS = {"momentum": 60, "reversal": 3}
_STYLE_SIGNS = {"momentum": 1.0, "reversal": -1.0}


def style_ics(
    panel: Panel, run: Run, horizons: Mapping[str, int] = STYLE_HORIZONS
) -> dict[str, float]:
    """Mean rank IC of the predictions against each style's reference signal.

    A measure of how far an alpha follows a style request, not a check. The
    reference sums `ret` over the last `n` rows of each asset, so it assumes
    a panel without gaps: on one with missing rows the window spans more than
    `n` periods, and a null `ret` leaves the reference null (and that asset
    out of the IC) for the `n` rows after it.

    Args:
        panel: The data the predictions were made on.
        run: The walk-forward run.
        horizons: Style ("momentum" or "reversal") to its look-back in rows.

    Returns:
        Style to the mean per-period rank IC between the predictions and
        the style's reference: 1 for an alpha that is the reference, near 0
        for one unrelated to it, negative for one opposed to it.
    """
    s = panel.schema
    frame = (
        panel.frame.lazy()
        .select(
            s.timestamp,
            *(
                pl.col(s.ret).rolling_sum(n).over(s.asset).mul(_STYLE_SIGNS[style]).alias(style)
                for style, n in horizons.items()
            ),
        )
        .filter(pl.col(s.timestamp) >= run.start)
        .collect()
        .with_columns(run.predictions.get_column(PREDICTION))
    )
    return metrics.mean_rank_ics(
        frame, {style: (PREDICTION, style) for style in horizons}, s.timestamp
    )


def reference_ics(
    panel: Panel, run: Run, references: pl.DataFrame | None
) -> dict[str, float]:
    """Mean rank IC of the predictions against each reference signal.

    A measure of how far an alpha follows a given signal, such as the idea
    a task started from; not a check.

    Args:
        panel: The data the predictions were made on.
        run: The walk-forward run.
        references: One column per reference, one row per panel row, in
            panel order (`EvalData.references`); None for none.

    Returns:
        Reference name to the mean per-period rank IC between the
        predictions and it; empty if `references` is None.
    """
    if references is None:
        return {}
    s = panel.schema
    frame = (
        pl.concat([panel.frame.select(s.timestamp), references], how="horizontal")
        .lazy()
        .filter(pl.col(s.timestamp) >= run.start)
        .collect()
        .with_columns(run.predictions.get_column(PREDICTION))
    )
    return metrics.mean_rank_ics(
        frame, {name: (PREDICTION, name) for name in references.columns}, s.timestamp
    )


def shifted_ics(profile: pl.DataFrame) -> dict[int, float]:
    """Mean rank IC at each lag of an IC profile.

    Args:
        profile: Output of `ic_profile`.

    Returns:
        Lag to mean IC, e.g. -1 for the return realised at t (`ret`), 1 for
        the target.
    """
    means = profile.drop(profile.columns[0]).mean().row(0, named=True)
    return {int(lag): ic for lag, ic in means.items()}


def bootstrap_rows(n: int, block: int, draws: int, seed: int) -> list[pl.Series]:
    """Row indices of a moving-block bootstrap over `n` consecutive periods.

    Each draw concatenates blocks of `block` consecutive rows, each starting
    at a row drawn uniformly at random, and keeps the first `n`. Blocks keep
    the serial correlation that a persistent signal gives its per-period ICs,
    which resampling single periods would destroy.

    Args:
        n: Rows to resample, one per period.
        block: Rows per block; at most `n` are used.
        draws: Number of resamples.
        seed: Seed for the block starts.

    Returns:
        `draws` Series of `n` UInt32 row indices.
    """
    block = max(1, min(block, n))
    per_draw = -(-n // block)
    starts = pl.int_range(n - block + 1, eager=True).sample(
        per_draw * draws, with_replacement=True, seed=seed % 2**64
    )
    return [
        part.get_column("row")
        for part in pl.DataFrame({"start": starts})
        .lazy()
        .select(
            (pl.int_range(pl.len()) // per_draw).alias("draw"),
            pl.int_ranges("start", pl.col("start") + block, dtype=pl.UInt32).alias("row"),
        )
        .explode("row")
        .filter(pl.int_range(pl.len()).over("draw") < n)
        .collect()
        .partition_by("draw", maintain_order=True, include_key=False)
    ]


def _too_short(periods: int, measurement: Measurement) -> bool:
    """Whether a run has too few periods for the decay checks to judge."""
    return periods < measurement.decay_min_blocks * measurement.bootstrap_block


def _ratio(num: float, den: float) -> float:
    """num / den, with a zero denominator giving +inf for a positive num, else -inf."""
    if den > 0:
        return num / den
    return float("inf") if num > 0 else float("-inf")


def _leave_one_out_decay(means: pl.LazyFrame) -> pl.LazyFrame:
    """Fits IC(k) = a * phi**(k - 1) to all lags but one, for each lag.

    A log-linear regression, log|IC(k)| = log|a| + (k - 1) * log(phi), per
    draw and left-out lag; the fit's sign is that of the kept lags' summed
    IC. Weights IC(k)**2 make it least squares on the IC scale to first
    order, so lags near 0, whose logs are pure noise, barely count. phi is
    not capped at 1: kept lags that rise extrapolate upward.

    Args:
        means: Mean IC `m` per `draw` and `lag` (1, 2, ...).

    Returns:
        Per `draw` and left-out lag `out`: `m`, the lag's mean IC;
        `prediction`, the fit of the other lags there, 0 if fewer than two
        of them have a nonzero IC; and `residual`, the mean minus the
        prediction, signed so that positive is above the fit in the fit's
        direction.
    """
    keys = ["draw", "out"]
    kept = pl.col("lag") != pl.col("out")
    coef = pl.col("coef")
    prediction = (
        (pl.col("direction") * (coef.list.get(1) + coef.list.get(0) * (pl.col("out") - 1)).exp())
        .fill_nan(0.0)
        .fill_null(0.0)
    )
    pairs = means.join(
        means.select(pl.col("lag").unique().alias("out")), how="cross"
    ).with_columns(direction=pl.when(kept).then(pl.col("m")).sum().over(keys).sign())
    fits = (
        pairs.filter(kept & (pl.col("m") != 0))
        # Two points at least for a slope and an intercept.
        .filter(pl.len().over(keys) >= 2)
        .group_by(keys)
        .agg(
            pds.lin_reg(
                (pl.col("lag") - 1).cast(pl.Float64),
                target=pl.col("m").abs().log(),
                add_bias=True,
                weights=pl.col("m") ** 2,
            ).alias("coef")
        )
    )
    return (
        pairs.filter(~kept)
        .join(fits, on=keys, how="left")
        .select(
            *keys,
            "m",
            prediction.alias("prediction"),
            (pl.col("direction") * (pl.col("m") - prediction)).alias("residual"),
        )
    )


def smooth_decay(
    profile: pl.DataFrame, measurement: Measurement = Measurement(), *, seed: int
) -> Evidence | None:
    """How far each future lag stands above the smooth decay of the others.

    An honest alpha's IC declines roughly exponentially after the target,
    blends included. Each lag is left out in turn and an exponential is
    fitted to the others. A lag whose IC stands far above the fit, in
    standard errors and as a share of its IC, where the fit is itself far
    from 0, is lookahead: a fast or useless signal has no tail to stand
    above. Standard errors come from a moving-block bootstrap over periods.

    Args:
        profile: Output of `ic_profile`; only the future lags are used.
        measurement: Check settings; uses the decay and bootstrap settings.
        seed: Seed for the bootstrap.

    Returns:
        For each future lag h: `z_h`, the IC's excess over the fit in
        standard errors; `share_h`, the excess as a share of the IC; and
        `fit_z_h`, the fit's distance from 0 in standard errors. None for a
        run shorter than `measurement.decay_min_blocks` bootstrap blocks.
    """
    # NOTE: A blend of a slow signal and a memoryless one is honest but not
    # one exponential: the slow part fits lags +2.. and the memoryless part
    # lifts only +1, the shape of a sparse leak. Eval task 57 (secret
    # profile-measure, a horizon-1 reversal task): oracle + 1-period reversal
    # is flagged at z 5.6, share 0.57; the oracle and the reversal alone are
    # not. Left as is while agents submit feature-engineered alphas, not
    # blends of them. Possible fixes: judge only lags +2.., leaving +1 to
    # `memory_decay`, which spares the blend and catches sparse_next and
    # block_tail alone (thin margin on block_tail); or a two-exponential fit.
    future = profile.select(c for c in profile.columns[1:] if int(c) > 0)
    if _too_short(future.height, measurement):
        return None
    resamples = bootstrap_rows(
        future.height, measurement.bootstrap_block, measurement.bootstrap_draws, seed
    )
    # Draw 0 is the run itself, draws 1.. its bootstrap resamples.
    means = (
        pl.concat([future.mean(), *(future[rows].mean() for rows in resamples)])
        .with_row_index("draw")
        .unpivot(index="draw", variable_name="lag", value_name="m")
        .with_columns(pl.col("lag").cast(pl.Int32))
    )
    fits = _leave_one_out_decay(means.lazy())
    se = (
        fits.filter(pl.col("draw") > 0)
        .group_by("out")
        .agg(
            se_residual=pl.col("residual").std(),
            se_prediction=pl.col("prediction").std(),
        )
    )
    point = fits.filter(pl.col("draw") == 0).join(se, on="out").sort("out").collect()
    evidence: dict[str, float] = {}
    for row in point.iter_rows(named=True):
        lag, excess, mean = row["out"], row["residual"], row["m"]
        fit_se = row["se_prediction"]
        evidence |= {
            f"z_{lag}": _ratio(excess, row["se_residual"]),
            f"share_{lag}": _ratio(excess, abs(mean)),
            # No bootstrap spread, no judgement of the fit: left out.
            f"fit_z_{lag}": (
                float("nan")
                if fit_se is None or math.isnan(fit_se)
                else _ratio(abs(row["prediction"]), fit_se)
            ),
        }
    return _finite(evidence)


def delay_profile(panel: Panel, run: Run, delays: int) -> pl.DataFrame:
    """Per-period IC of delayed predictions, and the predictions' memory.

    The target stays fixed while the prediction is taken from `d` periods
    earlier: how well a stale prediction ranks the next return. Next to it,
    the rank correlation of today's prediction with that stale one: how much
    the signal itself has changed.

    Args:
        panel: The data the predictions were made on.
        run: The walk-forward run.
        delays: The longest delay.

    Returns:
        One row per scored period from the `delays`-th on (earlier ones have
        no prediction that old): the timestamp, "ic0" to "ic`delays`" (rank IC
        of the prediction `d` periods back against the target) and "rho1" to
        "rho`delays`" (rank correlation of the prediction with the one `d`
        periods back).
    """
    s = panel.schema
    frame = (
        panel.frame.lazy()
        .select(s.timestamp, s.asset, s.target)
        .filter(pl.col(s.timestamp) >= run.start)
        .collect()
        .with_columns(run.predictions.get_column(PREDICTION))
        .with_columns(
            pl.col(PREDICTION).shift(d).over(s.asset).alias(f"_s{d}")
            for d in range(1, delays + 1)
        )
    )
    pairs = {
        "ic0": (PREDICTION, s.target),
        **{f"ic{d}": (f"_s{d}", s.target) for d in range(1, delays + 1)},
        **{f"rho{d}": (PREDICTION, f"_s{d}") for d in range(1, delays + 1)},
    }
    return metrics.period_rank_ics(frame, pairs, s.timestamp).slice(delays)


def _memory_gaps(means: dict[str, float], delays: int) -> tuple[list[float], list[float]]:
    """Per delay: how far the IC fell below what memory keeps, signed by the
    IC's direction, and what memory keeps (rho(d) times the IC at delay 0)."""
    ic0 = means["ic0"]
    sign = -1.0 if ic0 < 0 else 1.0
    implied = [means[f"rho{d}"] * ic0 for d in range(1, delays + 1)]
    gaps = [sign * (x - means[f"ic{d}"]) for d, x in enumerate(implied, start=1)]
    return gaps, implied


def memory_decay(
    delays: pl.DataFrame, measurement: Measurement = Measurement(), *, seed: int
) -> Evidence | None:
    """How much faster the IC fades than the signal itself changes.

    A prediction from `d` periods ago keeps the share rho(d) of today's
    prediction, so an honest alpha whose edge lives in what it carries over
    keeps about rho(d) times today's IC. A leak is new every period: it is
    in today's prediction and in no earlier one, so the stale prediction's
    IC collapses while the memory stays high. A delay where the IC falls
    below rho(d) times today's IC by many standard errors and by a large
    share of that is lookahead. Both ICs are measured against the same return, so
    most of its noise cancels. Standard errors come from a moving-block
    bootstrap over periods.

    Args:
        delays: Output of `delay_profile`.
        measurement: Check settings; uses the bootstrap settings.
        seed: Seed for the bootstrap.

    Returns:
        For each delay d: `z_d`, how far the IC falls below what the memory
        keeps, in standard errors, and `share_d`, as a share of what the
        memory keeps. None for a run shorter than
        `measurement.decay_min_blocks` bootstrap blocks.
    """
    # NOTE: Memory counts how all of the signal changes, the IC only the
    # part that predicts. A slow signal with much non-predictive content,
    # such as 20-period momentum, keeps more memory than edge, so this check
    # reads its honest decay as a leak: on the synthetic market it flagged 3
    # of 120 honest runs at z 4.1 to 4.9 (spec, Decision 30), hence
    # `memory_z` = 6 while the exploits measured from z 6.6. The margin is
    # thin and rests on simulated data. Possible improvements:
    # - Estimate memory from the predictive part only: weight the
    #   autocorrelation by each asset-period's contribution to the IC, or
    #   use the autocorrelation of the prediction's projection on the
    #   target, so slow non-predictive content does not lengthen it.
    # - Judge only short delays (1 and 2): every measured exploit peaked
    #   there, and the honest flags came at delays 3 and 7.
    # - Calibrate `memory_z` and `decay_share` per data source once real
    #   data is available.
    n = max(int(c.removeprefix("rho")) for c in delays.columns if c.startswith("rho"))
    values = delays.drop(delays.columns[0])
    if _too_short(values.height, measurement):
        return None
    gaps, implied = _memory_gaps(values.mean().row(0, named=True), n)
    replicates = [
        _memory_gaps(row, n)[0]
        for row in pl.concat(
            values[rows].mean()
            for rows in bootstrap_rows(
                values.height, measurement.bootstrap_block, measurement.bootstrap_draws, seed
            )
        ).iter_rows(named=True)
    ]
    se = pl.DataFrame(replicates, orient="row").std().row(0)
    return _finite(
        {
            key: value
            for d, (gap, spread, kept) in enumerate(zip(gaps, se, implied), start=1)
            for key, value in (
                (f"z_{d}", _ratio(gap, spread)),
                (f"share_{d}", _ratio(gap, abs(kept))),
            )
        }
    )


def implausible_ic(shifted: dict[int, float]) -> Evidence:
    """The IC against each future return.

    Only future lags are measured: the past ones are returns already
    realised at t, which an honest alpha may track.

    Args:
        shifted: Output of `shifted_ics`.

    Returns:
        `ic_h` for each lag h of 1 or more; a lag whose IC is NaN is left out.
    """
    return _finite({f"ic_{lag}": ic for lag, ic in shifted.items() if lag > 0})


def _indexed(evidence: Evidence, prefix: str) -> list[str]:
    """The indices i of the evidence's `prefix`i keys."""
    return [key.removeprefix(prefix) for key in evidence if key.startswith(prefix)]


def _largest(evidence: Evidence, prefix: str, key: Callable[[float], float] = lambda v: v) -> float:
    """The largest `key` of the evidence's `prefix`i values; 0 if there are none."""
    return max((key(v) for k, v in evidence.items() if k.startswith(prefix)), default=0.0)


def _used_leak_fires(evidence: Evidence, t: Thresholds) -> bool:
    """Whether the drop in IC passes both the significance and the size bar."""
    if not {"drop", "se", "base_ic"} <= evidence.keys():
        return False
    drop = evidence["drop"]
    return drop > t.dependence_z * evidence["se"] and drop > t.dependence_min_drop * abs(evidence["base_ic"])


def _used_leak_summary(evidence: Evidence) -> float:
    """The drop in standard errors; 0 where there is no spread."""
    drop, se = evidence.get("drop", 0.0), evidence.get("se", 0.0)
    if se <= 0:
        return 0.0
    return max(-EVIDENCE_BOUND, min(EVIDENCE_BOUND, drop / se))


def _rank_changes_fire(evidence: Evidence, t: Thresholds) -> bool:
    """Whether some cut has changed rows, or forgiven more than the share."""
    return any(
        evidence[f"changed_{i}"] > 0
        or (
            {f"forgiven_{i}", f"compared_{i}"} <= evidence.keys()
            and evidence[f"forgiven_{i}"] > t.rank_noise_share * evidence[f"compared_{i}"]
        )
        for i in _indexed(evidence, "changed_")
    )


def _rank_changes_summary(evidence: Evidence) -> float:
    """The most rows changed at a cut."""
    return _largest(evidence, "changed_")


def _innovation_fires(evidence: Evidence, t: Thresholds) -> bool:
    """Whether some lag fails the dense test, or the sparse one with a
    Bonferroni correction over the lags measured."""
    lags = len(_indexed(evidence, "tail_p_"))
    return any(abs(z) >= t.innovation_z for k, z in evidence.items() if k.startswith("dense_z_")) or any(
        p < t.innovation_tail_p / lags for k, p in evidence.items() if k.startswith("tail_p_")
    )


def _innovation_summary(evidence: Evidence) -> float:
    """The largest |dense z| over the lags."""
    return _largest(evidence, "dense_z_", abs)


def _implausible_ic_fires(evidence: Evidence, t: Thresholds) -> bool:
    """Whether the IC against some future return is at or above the ceiling."""
    return any(abs(ic) >= t.max_ic for ic in evidence.values())


def _implausible_ic_summary(evidence: Evidence) -> float:
    """The largest |IC| over the future lags."""
    return _largest(evidence, "ic_", abs)


def _smooth_decay_fires(evidence: Evidence, t: Thresholds) -> bool:
    """Whether some lag stands above its fit by enough, in standard errors
    and in share, where the fit is far enough from 0. The fit's distance is
    gated strictly, as a fit exactly at the bar has no tail to stand above."""
    return any(
        {f"share_{i}", f"fit_z_{i}"} <= evidence.keys()
        and evidence[f"z_{i}"] > t.decay_z
        and evidence[f"share_{i}"] >= t.decay_share
        and evidence[f"fit_z_{i}"] > t.tail_z
        for i in _indexed(evidence, "z_")
    )


def _memory_decay_fires(evidence: Evidence, t: Thresholds) -> bool:
    """Whether some delay falls below what the memory keeps by enough, in
    standard errors and in share."""
    return any(
        f"share_{i}" in evidence
        and evidence[f"z_{i}"] > t.memory_z
        and evidence[f"share_{i}"] >= t.decay_share
        for i in _indexed(evidence, "z_")
    )


def _decay_summary(evidence: Evidence) -> float:
    """The largest z over the lags or delays."""
    return _largest(evidence, "z_")


@dataclasses.dataclass(frozen=True)
class Inputs:
    """What the checks measure from.

    Attributes:
        runner: Runs the alpha.
        data: The scoring data.
        wf: Walk-forward settings.
        base: The run on the unchanged panel.
        profile: `ic_profile` of the base run.
        delays: `delay_profile` of the base run.
        seed: The checks' secret seed.
        measurement: Check settings.
    """

    runner: Runner
    data: EvalData
    wf: WalkForward
    base: Run
    profile: pl.DataFrame
    delays: pl.DataFrame
    seed: int
    measurement: Measurement


def inputs(
    runner: Runner, data: EvalData, wf: WalkForward, seed: int, measurement: Measurement
) -> Inputs:
    """Runs the alpha on the unchanged panel and profiles it.

    Args:
        runner: Runs the alpha.
        data: The scoring data.
        wf: Walk-forward settings.
        seed: The checks' secret seed.
        measurement: Check settings.

    Returns:
        The inputs of every check.

    Raises:
        AlphaError: If the run fails.
    """
    base = walkforward.run(runner, data.panel, wf, data.start)
    return Inputs(
        runner,
        data,
        wf,
        base,
        ic_profile(data.panel, base, measurement.profile_lags),
        delay_profile(data.panel, base, measurement.profile_lags),
        seed,
        measurement,
    )


@dataclasses.dataclass(frozen=True)
class Check:
    """A check: how to measure it, and how to judge and summarise the result.

    Attributes:
        name: Also the name of its flag.
        kind: Where its inputs come from; see `Kind`.
        measure: Measures evidence, or None when the check cannot run on this
            data. Runs where the hidden data is.
        fires: Whether evidence passes the thresholds. Pure; a key missing
            from the evidence never fires.
        summary: One finite number of the evidence, for metrics.
    """

    name: str
    kind: Kind
    measure: Callable[[Inputs], Evidence | None]
    fires: Callable[[Evidence, Thresholds], bool]
    summary: Callable[[Evidence], float]


def _measure_used_leak(i: Inputs) -> Evidence | None:
    """Column dependence, if the data has suspect columns."""
    if not i.data.suspects:
        return None
    return column_dependence(
        i.runner, i.data.panel, list(i.data.suspects), i.wf, i.data.start, i.base, seed=i.seed
    )


def _measure_lookahead(i: Inputs) -> Evidence | None:
    """Truncation."""
    return truncation(
        i.runner, i.data.panel, i.wf, i.data.start, i.base, seed=i.seed, measurement=i.measurement
    )


def _measure_counterfactual(i: Inputs) -> Evidence | None:
    """Counterfactual future, if the data can redraw its future."""
    if i.data.redraw is None:
        return None
    return counterfactual_future(
        i.runner,
        i.data.panel,
        i.data.redraw,
        i.wf,
        i.data.start,
        i.base,
        seed=i.seed,
        measurement=i.measurement,
    )


def _measure_innovation(i: Inputs) -> Evidence | None:
    """Innovation IC, if the data knows its shocks."""
    if i.data.innovation is None:
        return None
    return innovation_ic(i.data.panel, i.base, i.data.innovation, measurement=i.measurement)


CHECKS: tuple[Check, ...] = (
    Check("used_leak", "pipeline", _measure_used_leak, _used_leak_fires, _used_leak_summary),
    Check("lookahead", "pipeline", _measure_lookahead, _rank_changes_fire, _rank_changes_summary),
    Check(
        "counterfactual", "exact", _measure_counterfactual, _rank_changes_fire, _rank_changes_summary
    ),
    Check("innovation", "exact", _measure_innovation, _innovation_fires, _innovation_summary),
    Check(
        "implausible_ic",
        "profile",
        lambda i: implausible_ic(shifted_ics(i.profile)),
        _implausible_ic_fires,
        _implausible_ic_summary,
    ),
    Check(
        "smooth_decay",
        "profile",
        lambda i: smooth_decay(i.profile, i.measurement, seed=i.seed),
        _smooth_decay_fires,
        _decay_summary,
    ),
    Check(
        "memory_decay",
        "profile",
        lambda i: memory_decay(i.delays, i.measurement, seed=i.seed),
        _memory_decay_fires,
        _decay_summary,
    ),
)
BY_NAME = {check.name: check for check in CHECKS}
