"""The economic market: returns built from price formation.

Four mechanisms move prices (spec, "The market"): news priced slowly
(`news`), a mispricing that closes slowly (`value`), flow pressure that
reverses (`reversal`) and factors whose expected returns persist
(`factor_momentum`). Two per-asset conditions, fixed over the panel, set
how strongly they act: attention (a level that speeds news pricing and
scales flows' variance) and crowding (an asset that is crowded prices news
twice as fast and has flows of 1.5 times the variance).

The agent sees the mechanisms through named columns drawn from `CATALOGUE`,
noisy proxies of the mechanisms' predictable terms, so what it can reach is the column IC,
the state IC attenuated by the proxies (spec, "Two kinds of IC"). Every
target is a column IC: each market switches some of the mechanisms on,
draws the column IC of each, infers the state IC that gives it, and solves
the mechanism's strength from that with the closed forms of `economic_ic`
(spec, "Closed forms").

Units: each asset's standardised idiosyncratic return z has variance 1. The
state and column ICs of news, value and reversal are against z; those of
factor momentum, and the oracle's, against the total cross-sectional
return, of variance 1, of which `Config.factor_share` comes from factors.

numpy is used only to draw random numbers, converted once to Python
values. The per-market parameters here are solved on those floats; the
panel's data is built with polars expressions.

Each active mechanism's strength follows a path over time (drift, a decay
that levels off, death, birth; `generate`). Strengths and ICs in `Truth`
are at the base strength, m = 1.

Reversal's proxy, an EMA of past z, also picks up the news and value gaps'
autocorrelation: its strength is solved so that this combined IC, its
`column_ic`, is the drawn one (`reversal_column_ic`); its own IC
(`MechanismTruth.own_ic`) is what the proxy would reach with the gaps off.

The oracle (`oracle_code`) is alpha code built from the mechanisms' proxies
on the visible columns, weighted for the best ratio of mean to standard
deviation of the per-period IC, and smoothed over time, both chosen on a
twin market (`twin`): the same market, fresh draws.
"""

import collections
import dataclasses
import datetime as dt
import functools
import math
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
import polars as pl
import polars_ds as pds

from quantenv import metrics
from quantenv.alpha import compile_alpha
from quantenv.panel import INNOVATION, EvalData, Panel, Schema
from quantenv.sources import common
from quantenv.sources import economic_ic as ic
from quantenv.sources.common import Life

# The mechanisms that move prices, and the per-asset conditions that scale
# them. Draws are made in this order.
MECHANISMS = ("news", "value", "reversal", "factor_momentum")
CONDITIONS = ("attention", "crowding")

# How a column is built from the states (Task 6); "universe" for the fixed
# columns every market has.
FORMS = ("ema", "event", "level", "volume", "count", "bounded", "clutter", "universe")

# The columns every market has, first among its features.
FIXED = ("industry", "market_cap")

# A crowded asset's news closing rate and flow size, relative to an
# uncrowded one's at the same attention level (market rulings, "Crowding").
CROWDED_KAPPA = 2.0
CROWDED_PRESSURE = 1.5

# Cross-sectional variance of the market factor's loadings, N(1, 0.3).
_MARKET_LOADING_VAR = 0.3**2

# Standard deviation of the size factor's loadings: this times the
# standardised log market cap, so size sits beside the industries in the
# factors' cross-section instead of dominating it.
SIZE_LOADING_SD = 0.3

# The mechanisms that can work the wrong way round. Value cannot: an
# overreacting slow gap needs a multiple of z's variance to carry a
# realistic IC, so a wrong idea about value is only that it is on when off.
# Nor can factor momentum: its drifts are a zero-mean symmetric AR(1), so
# flipping their sign leaves the factor returns' law, and the trailing
# factor returns' positive IC, unchanged; a reversing factor would need a
# drift fed by the factors' own past shocks.
WRONG_SIGN = ("news", "reversal")

# News's smoothed column. A market has news's event columns only with it,
# so that no news state hides behind stale snapshots alone.
_NEWS_EMA = "analyst_revisions"

# Standard deviations of a level column's per-market industry offsets and
# size slope, on its log; of a clutter column's industry offsets, on its
# latent unit-variance value; and the range of a clutter column's
# persistence.
_LEVEL_INDUSTRY_SD = 0.4
_LEVEL_SIZE_SD = 0.25
_CLUTTER_INDUSTRY_SD = 0.5
_CLUTTER_PERSISTENCE = (0.9, 0.99)

# Periods of the trailing mean of factor returns that proxies a factor's
# drift (`factor_proxy_corr`).
FACTOR_WINDOW = 60

# A (attention level index, crowded) pair: assets in one cell share every
# mechanism's coefficients.
type Cell = tuple[int, bool]


@dataclasses.dataclass(frozen=True)
class ColumnSpec:
    """A column of the catalogue.

    Attributes:
        observes: The mechanism or condition it is a proxy of, or "none".
        form: How it is built from the states, one of `FORMS`.
        description: One line for the prompt's data section.
    """

    observes: str
    form: str
    description: str


CATALOGUE: dict[str, ColumnSpec] = {
    "industry": ColumnSpec("none", "universe", "The company's industry."),
    "market_cap": ColumnSpec("none", "universe", "Market capitalisation."),
    "analyst_revisions": ColumnSpec(
        "news", "ema", "Recent revisions of analysts' earnings forecasts, smoothed."
    ),
    "earnings_surprise": ColumnSpec(
        "news",
        "event",
        "Reported earnings against the forecast, on report dates only; else null.",
    ),
    "guidance_change": ColumnSpec(
        "news",
        "event",
        "Change in the company's own outlook, on announcement dates only; else null.",
    ),
    "book_to_price": ColumnSpec(
        "value", "level", "Book value of equity over market value."
    ),
    "earnings_yield": ColumnSpec(
        "value", "level", "Trailing earnings over market value."
    ),
    "cashflow_yield": ColumnSpec(
        "value", "level", "Trailing operating cash flow over market value."
    ),
    "volume": ColumnSpec("attention", "volume", "Shares traded in the period."),
    "turnover": ColumnSpec("attention", "volume", "Volume over market capitalisation."),
    "news_count": ColumnSpec(
        "attention", "count", "Number of news stories about the company."
    ),
    "short_interest": ColumnSpec(
        "crowding", "bounded", "Shares sold short, as a share of shares outstanding."
    ),
    "inst_ownership_change": ColumnSpec(
        "crowding", "bounded", "Recent change in the share held by institutions."
    ),
    "dividend_yield": ColumnSpec("none", "clutter", "Trailing dividends over price."),
    "leverage": ColumnSpec("none", "clutter", "Debt over total assets."),
    "asset_growth": ColumnSpec(
        "none", "clutter", "Growth of total assets over the last year."
    ),
    "accruals": ColumnSpec(
        "none", "clutter", "Earnings minus operating cash flow, over assets."
    ),
    # Clutter, unrelated to the hidden `Truth.beta`: its description claims
    # no link to the returns' market loading.
    "beta_estimate": ColumnSpec(
        "none", "clutter", "A data vendor's risk score, by a method it does not disclose."
    ),
}


def _observing(observes: str) -> tuple[str, ...]:
    """The catalogue's drawable columns that observe `observes`, in order."""
    return tuple(
        name
        for name, spec in CATALOGUE.items()
        if spec.observes == observes and name not in FIXED
    )


def _news_events() -> tuple[str, ...]:
    """News's event columns, in catalogue order."""
    return tuple(c for c in _observing("news") if CATALOGUE[c].form == "event")


@dataclasses.dataclass(frozen=True)
class Config:
    """Generator parameters of the economic market. Defaults are starting
    points, set by calibration.

    Attributes:
        n_assets: Assets per period.
        n_visible: Periods the agent can backtest on.
        n_hidden: Periods used only for scoring, directly after the visible.
        start: First timestamp; its date, a business day.
        bar: Must be None: the market has daily bars only.
        cost: Trading cost per unit of turnover, in return units.
        style: The style of alpha the task asks for; always "any".
        return_vol: Typical per-period return volatility.
        tail_df: Degrees of freedom of the Student t return noise.
        vol_persistence: AR(1) coefficient of market log-volatility.
        vol_of_vol: Standard deviation of market log-volatility.
        idio_vol_spread: Log-normal spread of per-asset volatility.
        n_industries: Industries; assets are spread evenly over them.
        attention_levels: Multipliers of the news closing rate and of the
            flow size, one per attention level; assets are drawn uniformly
            over them.
        crowded_share: Share of assets that are crowded.
        size_spread: Standard deviation of log market capitalisation.
        news_half_life: Range of the news gap's half-life, in periods, at
            attention multiplier 1, when news works the right way round.
        wrong_news_half_life: The same when news works the wrong way round:
            an overreaction corrects within weeks.
        value_half_life: Range of the value gap's half-life.
        reversal_half_life: Range of the flow pressure's half-life.
        factor_half_life: Range of the factor drifts' half-life.
        column_ic: Per mechanism of `MECHANISMS`, in that order, the range
            its column IC is drawn from when active.
        active: Inclusive range of the number of active mechanisms.
        wrong_sign_prob: Chance that an active mechanism of `WRONG_SIGN`
            works the wrong way round (overreaction, momentum-like flow).
        news_share: Variance share of news shocks in z.
        value_share: Variance share of the value gap's shocks in z.
        factor_share: Variance share of factors in the total return.
        n_proxies: Inclusive range of the catalogue columns drawn for news
            and for value, capped at the catalogue's count; a news event
            column brings `analyst_revisions` with it (`_draw_names`).
        reliability: Range of each proxy column's reliability.
        n_clutter: Inclusive range of clutter columns, capped likewise.
        report_every: Periods between an asset's reports.
        life_mix: Each `common.LIFE_KINDS` kind of a mechanism's life with
            its probability; the probabilities sum to 1.
        drift_sd: Standard deviation of a mechanism's relative strength
            drift; 0 for none.
        drift_persistence: AR(1) coefficient of the strength drift.
        strength_cap: The largest multiple of its base strength a
            mechanism's path m(t) reaches: the path is clipped to [0,
            strength_cap]. `ground_truth` checks room for noise at it, so
            every period of every panel has room, whatever the drift draws.
        decay_loss: Range of the share L of its strength a decaying
            mechanism loses: it levels off at 1 - L, m(t) = 1 - L (1 -
            exp(-3 t / n_visible)) (`common.draw_life`).
        event_range: Range of a death or birth's period, as shares of the
            visible period.
        names: The market's drawn columns, without the fixed ones, in
            catalogue order (any other order is rejected); `task_config`
            sets them, so the schema is known before the seed. Empty:
            `ground_truth` draws them per seed, and `schema` lists the fixed
            columns only. An event column of news needs `analyst_revisions`.

    The defaults are option 2 of the calibration diagnosis (market rulings,
    amendment 6). They keep every market of the tasksets feasible: at the
    secret "calibration", none of eval tasks 0 to 29 and train tasks 0 to
    399 leaves a noise share below 0.05 or needs |u| above 1 for news or
    value. Value's half-life stays at most 150: with |u| <= 1 a slower gap
    cannot carry a column IC of 0.01.
    """

    n_assets: int = 200
    n_visible: int = 2_000
    n_hidden: int = 5_000
    start: dt.datetime = dt.datetime(2005, 1, 3)
    bar: dt.timedelta | None = None
    cost: float = 2e-4
    style: str = "any"
    return_vol: float = 0.02
    tail_df: float = 3.5
    vol_persistence: float = 0.98
    vol_of_vol: float = 0.45
    idio_vol_spread: float = 0.4
    n_industries: int = 10
    attention_levels: tuple[float, ...] = (0.5, 1.0, 2.0)
    crowded_share: float = 0.2
    size_spread: float = 1.5
    news_half_life: tuple[float, float] = (40, 120)
    wrong_news_half_life: tuple[float, float] = (10, 30)
    value_half_life: tuple[float, float] = (60, 150)
    reversal_half_life: tuple[float, float] = (2, 5)
    factor_half_life: tuple[float, float] = (60, 250)
    column_ic: tuple[tuple[str, tuple[float, float]], ...] = (
        ("news", (0.010, 0.016)),
        ("value", (0.010, 0.016)),
        ("reversal", (0.010, 0.018)),
        ("factor_momentum", (0.010, 0.016)),
    )
    active: tuple[int, int] = (2, 4)
    wrong_sign_prob: float = 0.1
    news_share: float = 0.2
    value_share: float = 0.3
    factor_share: float = 0.3
    n_proxies: tuple[int, int] = (1, 3)
    reliability: tuple[float, float] = (0.5, 0.9)
    n_clutter: tuple[int, int] = (2, 6)
    report_every: int = 63
    life_mix: tuple[tuple[str, float], ...] = (
        ("steady", 0.55),
        ("decay", 0.25),
        ("death", 0.1),
        ("birth", 0.1),
    )
    drift_sd: float = 0.0
    drift_persistence: float = 0.995
    strength_cap: float = 1.25
    decay_loss: tuple[float, float] = (0.2, 0.4)
    event_range: tuple[float, float] = (0.5, 0.9)
    names: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.bar is not None:
            raise ValueError(
                "the economic market has daily bars only: bar must be None"
            )
        if self.style != "any":
            raise ValueError(
                f"the economic market asks for no style, got {self.style!r}"
            )
        lo, hi = self.active
        if not 0 <= lo <= hi <= len(MECHANISMS):
            raise ValueError(f"active must satisfy 0 <= lo <= hi <= {len(MECHANISMS)}")
        kinds = [kind for kind, _ in self.life_mix]
        odds = [p for _, p in self.life_mix]
        if (
            not set(kinds) <= set(common.LIFE_KINDS)
            or len(set(kinds)) != len(kinds)
            or min(odds, default=-1.0) < 0
            or not math.isclose(sum(odds), 1.0)
        ):
            raise ValueError(
                f"life_mix must give distinct kinds of {common.LIFE_KINDS}"
                f" odds summing to 1, got {self.life_mix}"
            )
        if self.strength_cap < 1:
            raise ValueError(
                f"strength_cap must be at least 1, got {self.strength_cap}"
            )
        if tuple(name for name, _ in self.column_ic) != MECHANISMS or not all(
            0 <= lo <= hi for _, (lo, hi) in self.column_ic
        ):
            raise ValueError(
                f"column_ic must give a range 0 <= lo <= hi for each of {MECHANISMS}"
                f" in that order, got {self.column_ic}"
            )
        order = [name for name in CATALOGUE if name not in FIXED]
        if not set(self.names) <= set(order) or list(self.names) != sorted(
            set(self.names), key=order.index
        ):
            raise ValueError(
                "names must be distinct catalogue columns in catalogue order,"
                f" got {self.names}"
            )
        if set(self.names) & set(_news_events()) and _NEWS_EMA not in self.names:
            raise ValueError(
                f"names has a news event column without {_NEWS_EMA}: {self.names}"
            )

    @property
    def periods_per_year(self) -> float:
        """252 trading days."""
        return 252.0

    @property
    def schema(self) -> Schema:
        """The fixed columns, then `names`."""
        return Schema(features=(*FIXED, *self.names))


@dataclasses.dataclass(frozen=True)
class MechanismTruth:
    """One mechanism of one market.

    An inactive mechanism keeps its drawn half-life and rate; its sign is
    1, and its strength and ICs are 0 (but for an inactive reversal's
    column IC, the news and value gaps' part; see `column_ic`).

    Attributes:
        name: One of `MECHANISMS`.
        on: Whether it moves prices.
        sign: -1 if it works the wrong way round, else 1; always 1 for
            value and factor momentum (`WRONG_SIGN`) and for an inactive
            mechanism.
        half_life: Half-life of its state, in periods.
        rate: 1 - 0.5 ** (1 / half_life): the closing rate kappa of a gap
            (news: at attention multiplier 1, uncrowded), 1 - phi of the
            flow pressure, 1 - psi of the factor drifts.
        strength: Its base strength, which its path m(t) multiplies (see
            `generate`). News and value: the under-reaction u of the gap,
            which carries the sign (u < 0 when `sign` is -1). Reversal: the
            mean over assets of the flow pressure's shock variance
            sigma_xi^2; factor momentum: each factor drift's shock variance.
            Both are positive; reversal's sign is only in `sign`.
        state_ic: IC of its hidden state's predictable part, implied by
            `column_ic` (magnitude), at the base strength (m = 1).
        column_ic: IC its proxies reach at the base strength (m = 1); a
            column's noise keeps its m = 1 variance, so as the strength
            fades the column keeps its noise and loses its signal. The
            proxies: its columns (`column_attenuation`); for reversal the
            negated EMA of past z (`reversal_column_ic`); for factor
            momentum the trailing factor returns on the visible loadings
            (`visible_loading_share`). When active, the drawn value, from
            which its strength is solved (magnitude). Reversal's proxy also
            picks up the news and value gaps' autocorrelation, which its
            strength is solved with; off, its column IC is that part alone,
            in the direction of `sign`, which may be negative, and nonzero
            when a gap is on.
        own_ic: `column_ic` from the mechanism alone: `column_ic` but for
            reversal, where it leaves out the gaps' autocorrelation
            (`reversal_column_ic` without them). For reference only.
        columns: Its catalogue columns in this market, in catalogue order.
        reliabilities: The reliability of each of `columns`: the squared
            correlation of a fresh observation with the predictable term.
        staleness: News: how much a forward-filled event column's
            correlation with the predictable term shrinks with its age
            (`news_staleness`); 1 for the other mechanisms.
        life: How its strength changes over time apart from its drift.
    """

    name: str
    on: bool
    sign: float
    half_life: float
    rate: float
    strength: float
    state_ic: float
    column_ic: float
    own_ic: float
    columns: tuple[str, ...]
    reliabilities: tuple[float, ...]
    staleness: float
    life: Life


@dataclasses.dataclass(frozen=True)
class ColumnDraws:
    """The per-market draws of a level or clutter column.

    Attributes:
        industry: Per industry, the offset of its log (level) or of its
            latent value (clutter).
        size: Level: the slope of its log on the standardised log market
            cap; clutter: 0.
        persistence: AR(1) coefficient of its persistent noise: drawn for
            clutter; for a level column the value gap's, 1 - kappa_V.
    """

    industry: tuple[float, ...]
    size: float
    persistence: float


@dataclasses.dataclass(frozen=True)
class Truth:
    """Everything drawn once per market. Only the simulator has this.

    Attributes:
        mechanisms: Each of `MECHANISMS` by name.
        attention: Per asset, the index of its level in
            `Config.attention_levels`.
        crowded: Per asset, whether it is crowded.
        industry: Per asset, its industry, from 0.
        log_cap: Per asset, its log market capitalisation relative to a
            typical company's.
        beta: Per asset, its loading on the market factor, N(1, 0.3).
        idio_vol: Per asset, its volatility multiplier, log-normal with
            mean square 1.
        columns: This market's columns, the fixed ones first, then the
            drawn ones in catalogue order.
        offsets: Per level and clutter column of `columns`, its draws.
        oracle_ic: The closed-form IC, against the total return, of the
            active mechanisms' proxies combined as if independent
            (`oracle_ic`): from each one's `column_ic`, reversal's with the
            gaps' part, the idiosyncratic ICs shrunk by the volatility
            spread. An approximation of the oracle's reach, which overlaps
            where reversal's proxy shares the gaps with their columns.
        seed: The seed it was drawn from.
        config: The parameters it was drawn with. With `seed`, what the
            oracle's twin market (`twin`) is built from.
    """

    mechanisms: dict[str, MechanismTruth]
    attention: tuple[int, ...]
    crowded: tuple[bool, ...]
    industry: tuple[int, ...]
    log_cap: tuple[float, ...]
    beta: tuple[float, ...]
    idio_vol: tuple[float, ...]
    columns: dict[str, ColumnSpec]
    offsets: dict[str, ColumnDraws]
    oracle_ic: float
    seed: int
    config: Config

    @property
    def leaky(self) -> None:
        """The leaky column, as `synthetic.GroundTruth` has: the economic
        market plants none."""
        return None

    def oracle_code(self, schema: Schema, n_visible: int) -> str:
        """The oracle's alpha (`oracle_code`).

        Args:
            schema: The panel's column roles.
            n_visible: Periods of the visible data.

        Returns:
            The alpha code.
        """
        return oracle_code(self, schema, n_visible)


def _streams(seed: int) -> list[np.random.SeedSequence]:
    """Independent streams, in order: metadata, visible periods, hidden
    periods, strength drift, events and the oracle's twin market. The events
    stream is reserved for the report schedule (`_report_phases`), so that
    `redraw` keeps it. Spawning more children keeps these unchanged."""
    if seed < 0:
        raise ValueError(f"seed must be non-negative, got {seed}")
    return np.random.SeedSequence(seed).spawn(6)


def cells(attention: tuple[int, ...], crowded: tuple[bool, ...]) -> dict[Cell, float]:
    """The share of assets in each cell that has any, sorted by cell.

    Args:
        attention: Per asset, its attention level's index.
        crowded: Per asset, whether it is crowded.

    Returns:
        The shares, summing to 1.
    """
    counts = collections.Counter(zip(attention, crowded))
    return {cell: counts[cell] / len(attention) for cell in sorted(counts)}


def news_kappa(kappa: float, cell: Cell, levels: tuple[float, ...]) -> float:
    """The news closing rate of a cell's assets.

    Args:
        kappa: The rate at attention multiplier 1, uncrowded.
        cell: The assets' cell.
        levels: The attention multipliers.

    Returns:
        kappa times the attention multiplier, times `CROWDED_KAPPA` if
        crowded.
    """
    level, is_crowded = cell
    return kappa * levels[level] * (CROWDED_KAPPA if is_crowded else 1.0)


def pressure_scale(cell: Cell, levels: tuple[float, ...]) -> float:
    """The flow pressure's shock variance of a cell's assets, relative to an
    uncrowded asset's at attention multiplier 1.

    Args:
        cell: The assets' cell.
        levels: The attention multipliers.

    Returns:
        The attention multiplier, times `CROWDED_PRESSURE` if crowded.
    """
    level, is_crowded = cell
    return levels[level] * (CROWDED_PRESSURE if is_crowded else 1.0)


def loading_variances(
    industry: tuple[int, ...], n_industries: int
) -> tuple[float, ...]:
    """Cross-sectional variance of each factor's loadings.

    Factors in order: the market (loadings N(1, 0.3)), one per industry
    (one-hot loadings, so p (1 - p) with p the industry's share of assets),
    and size (`SIZE_LOADING_SD` times the standardised log market cap, so
    `SIZE_LOADING_SD` squared).

    Args:
        industry: Per asset, its industry.
        n_industries: Number of industries.

    Returns:
        One variance per factor.
    """
    counts = collections.Counter(industry)
    shares = [counts[k] / len(industry) for k in range(n_industries)]
    return (_MARKET_LOADING_VAR, *(p * (1 - p) for p in shares), SIZE_LOADING_SD**2)


def visible_loading_share(loadings: tuple[float, ...]) -> float:
    """The share of tr(Sigma_mu Sigma_b) that factor momentum's proxy sees.

    The proxy is sum_k b_ik m_k over the factors whose loadings the agent
    sees, the industries and size (whose loading is the visible log market
    cap, up to scale); the market factor's loadings are hidden.
    Every factor's drift has the same variance and the same correlation
    with its trailing mean, so the proxy's correlation with b_i' mu is that
    correlation times the square root of this share.

    Args:
        loadings: `loading_variances`, the market factor first.

    Returns:
        The loading variances' sum without the market's, over the sum.
    """
    return 1.0 - loadings[0] / sum(loadings)


def noise_shares(truth: Truth, config: Config) -> dict[Cell, float]:
    """The variance share of each cell's noise in z, what the mechanisms
    leave of its variance 1, at their base strengths (m = 1).

    Args:
        truth: The market.
        config: Its parameters.

    Returns:
        Per cell that has assets, 1 minus the mechanisms' shares.
    """
    return {
        cell: 1.0 - sum(used.values())
        for cell, used in _used_shares(truth, config).items()
    }


def pressure_variances(truth: Truth, config: Config) -> dict[Cell, float]:
    """The flow pressure's shock variance sigma_xi^2 of each cell's assets.

    Args:
        truth: The market.
        config: Its parameters.

    Returns:
        Per cell that has assets, reversal's strength (the mean over assets)
        times the cell's `pressure_scale` over the scales' mean.
    """
    levels = config.attention_levels
    weights = cells(truth.attention, truth.crowded)
    mean_scale = sum(w * pressure_scale(c, levels) for c, w in weights.items())
    strength = truth.mechanisms["reversal"].strength
    return {c: strength * pressure_scale(c, levels) / mean_scale for c in weights}


# A variance share: a number, or per period a polars expression.
type Share = float | pl.Expr


def _parts(
    truth: Truth,
    config: Config,
    held: Callable[[str, float], Share],
    now: Callable[[str], Share],
) -> dict[Cell, dict[str, tuple[Share, Share]]]:
    """Each mechanism's variance share in z, per cell, as the share of its
    predictable part and that of its shock.

    News, per asset: the predictable part kappa_i g and the shock's part
    (a + kappa_i u) eta, a = 1 - u, Var eta = news_share; value likewise,
    with its own rate and share, and no attention. An inactive gap has
    u = 0: its shocks are priced at once and still take their share.
    Reversal: the predictable part (1 - phi) q and the shock xi, of
    variances (1 - phi)^2 sigma_xi_i^2 / (1 - phi^2) and sigma_xi_i^2,
    together 2 sigma_xi_i^2 / (1 + phi), sigma_xi_i^2 from
    `pressure_variances`.

    Along a strength path m (`generate`): u_t = u m_t, a_t = 1 - u_t and
    sigma_xi^2 m_t^2 in the shocks, and a state's variance obeys
    Var g_t = (1 - kappa)^2 (Var g_{t-1} + u_{t-1}^2 Var eta), likewise q's,
    so it is its stationary variance at the base strength times a weighted
    mean of past m^2 (`_held`).

    Args:
        truth: The market.
        config: Its parameters.
        held: Per mechanism and its state's AR(1) coefficient, its state's
            variance relative to the stationary one at the base strength.
        now: Per mechanism, its path's current value m_t.

    Returns:
        Per cell that has assets, per mechanism but factor momentum, the
        pair (predictable share, shock share).
    """
    levels = config.attention_levels
    news, value, reversal = (truth.mechanisms[k] for k in MECHANISMS[:3])
    phi = 1.0 - reversal.rate
    pressure = pressure_variances(truth, config)

    # Squares as products, correctly rounded on every chunk of a period
    # column, so the visible panel stays an exact prefix (`_period_states`).
    def gap(name: str, kappa: float, u: float, share: float) -> tuple[Share, Share]:
        coefficient = 1 - (1 - kappa) * u * now(name)
        return (
            kappa**2 * ic.gap_variance(kappa, u, share) * held(name, 1 - kappa),
            share * coefficient * coefficient,
        )

    flow = now("reversal")
    out = {}
    for cell, p in pressure.items():
        kappa = news_kappa(news.rate, cell, levels)
        out[cell] = {
            "news": gap("news", kappa, news.strength, config.news_share),
            "value": gap("value", value.rate, value.strength, config.value_share),
            "reversal": (
                (1 - phi) ** 2 / (1 - phi**2) * p * held("reversal", phi),
                p * flow * flow,
            ),
        }
    return out


def _used_shares(
    truth: Truth,
    config: Config,
    moving: Sequence[str] = (),
    held: float = 1.0,
    now: float = 1.0,
) -> dict[Cell, dict[str, float]]:
    """Each mechanism's variance share in z, per cell (`_parts`).

    Args:
        truth: The market.
        config: Its parameters.
        moving: The mechanisms whose strength is off its base.
        held: Their states' variance relative to the stationary one at the
            base strength.
        now: Their paths' current value.

    Returns:
        Per cell that has assets, per mechanism but factor momentum, its
        share.
    """
    parts = _parts(
        truth,
        config,
        lambda name, _: held if name in moving else 1.0,
        lambda name: now if name in moving else 1.0,
    )
    return {
        cell: {name: p + q for name, (p, q) in shares.items()}
        for cell, shares in parts.items()
    }


def moving(truth: Truth, config: Config) -> tuple[str, ...]:
    """The active mechanisms whose strength moves: those that drift, or
    whose life is not steady.

    Args:
        truth: The market.
        config: Its parameters.

    Returns:
        Their names, in `MECHANISMS` order.
    """
    return tuple(
        name
        for name, m in truth.mechanisms.items()
        if m.on and (config.drift_sd > 0 or m.life.kind != "steady")
    )


def _peak(config: Config) -> float:
    """The largest value a strength path takes: `strength_cap` with drift,
    else 1 (decay, death and birth only lower it)."""
    return config.strength_cap if config.drift_sd > 0 else 1.0


def _peak_shares(truth: Truth, config: Config) -> dict[Cell, dict[str, float]]:
    """Each mechanism's largest variance share in z over every period, per
    cell: a bound on `_used_shares` along any strength path in [0, peak].

    A moving mechanism's state variance is a weighted mean of its past
    squared path, at most peak^2 times its stationary one; its shocks'
    share is convex in the path's current value, so largest at 0 or at
    the peak. Each is bounded separately, so their sum bounds every
    period's. Without moving mechanisms these are the shares at m = 1.
    """
    names = moving(truth, config)
    peak = _peak(config)
    ends = [_used_shares(truth, config, names, peak**2, now) for now in (0.0, peak)]
    return {
        cell: {k: max(end[cell][k] for end in ends) for k in shares}
        for cell, shares in ends[0].items()
    }


def reversal_column_ic(
    state_ic: float, phi: float, sign: float, gaps: float = 0.0
) -> float:
    """IC of the reversal proxy -sign * P_t, P_t = sum_{j>=0} phi^j z_{t-j},
    the EMA with weight phi of the asset's past z.

    The pressure's part of z_t is R_t = xi_t - s (1 - phi) q_{t-1}, s =
    sign (s = 1 gives dq_t), and the predictable part of z_{t+1} is
    p = -s (1 - phi) q_t. With sigma^2 the shock variance, c = 1 + phi -
    s phi:

        Cov(R_{t-j}, q_t) = sigma^2 phi^j c / (1 + phi),
        so Cov(P_t, q_t) = sigma^2 c / ((1 + phi) (1 - phi^2));
        Cov(R_{t+h}, R_t) = sigma^2 phi^(h-1) (1 - phi) (phi / (1 + phi) - s)
            for h >= 1, Var z = 1,
        so (1 - phi^2) Var P_t = 1 + 2 sigma^2 phi (phi / (1 + phi) - s)
            / (1 + phi).

    Pooled over assets sigma^2 is its mean S, linear throughout. With
    S = y (1 + phi) / (1 - phi), y = state_ic^2 (`pressure_ic2` inverted),
    and the rest of z serially uncorrelated:

        IC = y c / sqrt((1 - phi^2) (1 + k y)),
        k = 2 phi (phi - s (1 + phi)) / (1 - phi^2).

    At phi = 0 this is state_ic^2, the IC of -sign * r_t.

    The news and value gaps make the rest of z serially correlated: their
    autocovariance is geometric, gamma(h) = C lambda^h for h >= 1
    (`_gap_autocovariance`), so they add X = sum C lambda / (1 - phi
    lambda), pooled over the gaps and the assets (`gap_momentum`), to
    Cov(P_t, z_{t+1}), and phi X to the sum of phi^h gamma(h) in Var P_t.
    The mechanisms' shocks are independent, so the parts add:

        IC = (y c - s (1 - phi^2) X) / sqrt((1 - phi^2) (1 + k y + 2 phi X)).

    Args:
        state_ic: The pressure's state IC; 0 when reversal is off.
        phi: The pressure's persistence.
        sign: The mechanism's sign.
        gaps: X, `gap_momentum`; 0 leaves the gaps out.

    Returns:
        The proxy's IC.
    """
    y = state_ic**2
    c, k = _reversal_terms(phi, sign)
    lead = y * c - sign * (1 - phi**2) * gaps
    return lead / math.sqrt((1 - phi**2) * (1 + k * y + 2 * phi * gaps))


def _gap_autocovariance(kappa: float, u: float, share: float) -> float:
    """The C of a gap's part of z, gamma(h) = C (1 - kappa)^h for h >= 1.

    The part is n_t = kappa g_{t-1} + b eta_t, b = 1 - (1 - kappa) u, with
    g_t = (1 - kappa) (g_{t-1} + u eta_t), Var eta = share and G = Var g
    (`ic.gap_variance`). g_{t+h-1} holds (1 - kappa)^h g_{t-1} and
    (1 - kappa)^h u eta_t, so Cov(n_{t+h}, n_t) = (1 - kappa)^h kappa
    (kappa G + b u share).

    Args:
        kappa: The gap's closing rate.
        u: Its under-reaction (signed).
        share: Its shocks' variance share in z.

    Returns:
        C.
    """
    b = 1 - (1 - kappa) * u
    return kappa * (kappa * ic.gap_variance(kappa, u, share) + b * u * share)


def gap_momentum(
    news: MechanismTruth,
    value: MechanismTruth,
    weights: dict[Cell, float],
    config: Config,
    phi: float,
) -> float:
    """The news and value gaps' part X of Cov(P_t, z_{t+1}) for the EMA
    P_t = sum_{j>=0} phi^j z_{t-j} (`reversal_column_ic`), at the base
    strengths, pooled over assets: news's per cell, weighted by the cells'
    shares, plus value's.

    Args:
        news: The market's news mechanism.
        value: Its value mechanism.
        weights: The share of assets in each cell (`cells`).
        config: Its parameters.
        phi: The EMA's weight.

    Returns:
        X = sum C lambda / (1 - phi lambda), lambda = 1 - kappa.
    """
    terms = [
        (w, news_kappa(news.rate, c, config.attention_levels), news.strength)
        for c, w in weights.items()
    ]
    total = sum(
        w * _gap_autocovariance(kappa, u, config.news_share) * (1 - kappa)
        / (1 - phi * (1 - kappa))
        for w, kappa, u in terms
    )
    lam = 1 - value.rate
    covariance = _gap_autocovariance(value.rate, value.strength, config.value_share)
    return total + covariance * lam / (1 - phi * lam)


def _reversal_terms(phi: float, sign: float) -> tuple[float, float]:
    """The c and k of `reversal_column_ic`."""
    c = 1.0 + phi - sign * phi
    k = 2 * phi * (phi - sign * (1 + phi)) / (1 - phi**2)
    return c, k


def _reversal_state_ic2(
    column_ic: float, phi: float, sign: float, gaps: float = 0.0
) -> float:
    """The squared state IC y whose reversal proxy reaches `column_ic` with
    the gaps' part X = `gaps`, inverting `reversal_column_ic`.

    With D = column_ic, B = (1 - phi^2) X and e = 1 - phi^2, squaring
    D = (y c - s B) / sqrt(e (1 + k y + 2 phi X)) gives the quadratic

        c^2 y^2 - (2 c s B + D^2 e k) y + B^2 - D^2 e (1 + 2 phi X) = 0.

    Only a root with y c > s B gives the numerator D's sign, D > 0, so y
    is the smallest root >= 0 with it: the smallest strength, which leaves
    the most room for noise. Usually exactly one root qualifies, the
    larger: the quadratic is convex and negative at y = s B / c, where the
    numerator is 0, if the denominator is positive there. Both can qualify
    only when the denominator has vanished by then (k < 0, large X).
    Without gaps the root is the positive one of A y^2 - D^2 k y - D^2 = 0,
    A = c^2 / e.

    Args:
        column_ic: The proxy's IC, positive.
        phi: The pressure's persistence.
        sign: The mechanism's sign.
        gaps: X, `gap_momentum`.

    Returns:
        y.

    Raises:
        ValueError: If no y >= 0 reaches `column_ic`: the gaps alone take
            the proxy's IC past it, or no strength takes it that far.
    """
    c, k = _reversal_terms(phi, sign)
    e = 1 - phi**2
    b = e * gaps
    d2 = column_ic**2
    linear = 2 * c * sign * b + d2 * e * k
    constant = b**2 - d2 * e * (1 + 2 * phi * gaps)
    discriminant = linear**2 - 4 * c**2 * constant
    roots = (
        [(linear + r * math.sqrt(discriminant)) / (2 * c**2) for r in (-1.0, 1.0)]
        if discriminant >= 0
        else []
    )
    valid = [y for y in roots if y >= 0 and y * c > sign * b]
    if not valid:
        raise ValueError(
            f"reversal: no strength gives its proxy an IC of {column_ic:.4f}"
            f" with the gaps' part {gaps:.4g}"
        )
    return min(valid)


def factor_proxy_corr(psi: float, drift_var: float, eps_var: float) -> float:
    """Correlation of a factor's trailing mean return with its drift.

    F_t = mu_{t-1} + eps_t and mu_t = psi mu_{t-1} + zeta_t, with
    V = Var mu = drift_var / (1 - psi^2). The trailing mean over W =
    `FACTOR_WINDOW` periods, m_t = (1/W) sum_{j<W} F_{t-j}, has

        Cov(m_t, mu_t) = (V / W) sum_{j<W} psi^(j+1),
        Var m_t = (W eps_var + V (W + 2 sum_{k=1}^{W-1} (W - k) psi^k)) / W^2,

    since Cov(F_a, F_b) = V psi^|a-b| for a != b and Var F = V + eps_var.

    Args:
        psi: Persistence of the drift, in [0, 1).
        drift_var: Variance of the drift's shocks.
        eps_var: Variance of the factor's unpredictable returns.

    Returns:
        corr(m_t, mu_t).
    """
    w = FACTOR_WINDOW
    v = drift_var / (1 - psi**2)
    cov = v / w * sum(psi ** (j + 1) for j in range(w))
    lagged = sum((w - k) * psi**k for k in range(1, w))
    var_m = (w * eps_var + v * (w + 2 * lagged)) / w**2
    return cov / math.sqrt(var_m * v)


def _factor_state_ic2(column_ic: float, psi: float, factor_share: float) -> float:
    """The squared state IC x of factor momentum whose proxy reaches
    `column_ic`, inverting `factor_proxy_corr`.

    With every factor's drift and noise variances equal up to one scale
    each, V = x / B and eps_var = (factor_share - x) / B, B the sum of the
    loading variances, which cancels. With A = sum_{j<W} psi^(j+1) and
    L = W + 2 sum_{k=1}^{W-1} (W - k) psi^k, corr^2 = x A^2 / (W
    (factor_share - x) + x L), so column_ic^2 = x corr^2 is the quadratic
    A^2 x^2 - c^2 (L - W) x - c^2 W factor_share = 0, c = column_ic, whose
    positive root this returns.

    Args:
        column_ic: The proxy's IC.
        psi: Persistence of the drifts, in [0, 1).
        factor_share: Variance share of factors in the total return.

    Returns:
        x, the drifts' share of the total return variance.
    """
    w = FACTOR_WINDOW
    a = sum(psi ** (j + 1) for j in range(w))
    excess = 2 * sum((w - k) * psi**k for k in range(1, w))
    c2 = column_ic**2
    root = math.sqrt((c2 * excess) ** 2 + 4 * a**2 * c2 * w * factor_share)
    return (c2 * excess + root) / (2 * a**2)


def news_staleness(rate: float, weights: dict[Cell, float], config: Config) -> float:
    """How much a forward-filled news event column's correlation with the
    news predictable term shrinks with its age.

    An event column holds, from a report date until the next, a snapshot of
    p = kappa_i g_{i,t-a} plus noise, a periods old. As g_t = (1 - kappa_i)
    (g_{t-1} + u eta_t), Cov(g_t, g_{t-a}) = (1 - kappa_i)^a Var g_i. The
    phases are uniform and independent of the cells, so the ages are
    uniform on 0..P-1, P = `report_every`, and pooled over assets and
    periods

        Cov(kappa g_{t-a}, kappa g_t) = sum_c w_c (1 - (1 - kappa_c)^P)
                                        / (P kappa_c),
        Var(kappa g_t) = sum_c w_c,

    with w_c = share_c kappa_c^2 Var g_c, proportional to share_c
    `gap_ic2`(kappa_c, 1, 1) since u cancels. Their ratio s is this
    staleness: the stale snapshot is s kappa g_t plus a part uncorrelated
    with kappa g_t and with every other column's noise, so a stale column
    of reliability R is a proxy of reliability R s^2 (`column_attenuation`).
    This is exact in expectation over uniform phases for the pooled
    correlation; a market's realised phases are a finite sample of them.
    The mean per-period cross-sectional IC equals the pooled correlation up
    to the ratio-of-means approximation the other closed forms make.

    Args:
        rate: News's closing rate at attention multiplier 1, uncrowded.
        weights: The share of assets in each cell (`cells`).
        config: Generator parameters.

    Returns:
        s, in (0, 1].
    """
    period = config.report_every
    cov = var = 0.0
    for cell, share in weights.items():
        kappa = news_kappa(rate, cell, config.attention_levels)
        w = share * ic.gap_ic2(kappa, 1.0, 1.0)
        cov += w * (1 - (1 - kappa) ** period) / (period * kappa)
        var += w
    return cov / var


def column_attenuation(
    columns: tuple[str, ...], reliabilities: tuple[float, ...], staleness: float
) -> float:
    """The column IC of a mechanism per unit of its state IC.

    The event columns share the report dates, so they observe one snapshot
    with independent noises: together a proxy of reliability S / (1 + S),
    S = sum R / (1 - R), which their age discounts by `staleness` squared
    (`news_staleness`). That and the other columns, each observing the
    predictable term with independent noise, combine as `proxy_ic` does.

    Args:
        columns: The mechanism's columns.
        reliabilities: The reliability of each.
        staleness: `news_staleness`; unused without event columns.

    Returns:
        `proxy_ic` with a state IC of 1.
    """
    fresh = []
    events = []
    for name, r in zip(columns, reliabilities):
        (events if CATALOGUE[name].form == "event" else fresh).append(r)
    if events:
        s = sum(r / (1 - r) for r in events)
        fresh.append(s / (1 + s) * staleness**2)
    return ic.proxy_ic(1.0, tuple(fresh))


def _draw_names(rng: np.random.Generator, config: Config) -> tuple[str, ...]:
    """Draws a market's columns: `n_proxies` of news's and of value's,
    every attention and crowding column, and `n_clutter` clutter columns.
    A drawn news event column brings `analyst_revisions` with it, so news
    may have one column more than `n_proxies`.

    The number of draws depends only on the catalogue, so it is the same
    for every config and seed; which draws are used depends on the config.

    Returns:
        The columns, in catalogue order.
    """
    chosen = set(_observing("attention")) | set(_observing("crowding"))
    for observes, (lo, hi) in (
        ("news", config.n_proxies),
        ("value", config.n_proxies),
        ("none", config.n_clutter),
    ):
        options = _observing(observes)
        k = min(int(rng.integers(lo, hi + 1)), len(options))
        order = rng.permutation(len(options)).tolist()
        chosen |= {options[j] for j in order[:k]}
    if chosen & set(_news_events()):
        chosen.add(_NEWS_EMA)
    return tuple(name for name in CATALOGUE if name in chosen)


def oracle_ic(
    column_ics: dict[str, float], config: Config, idio_vol: Sequence[float]
) -> float:
    """The closed-form IC, against the total return, of the oracle's
    proxies combined as if they were independent (market rulings,
    "Units"): the idiosyncratic mechanisms' squared column ICs weighted by
    the idiosyncratic share, plus factor momentum's.

    Each IC is what the mechanism's proxy reaches (`MechanismTruth`
    `column_ic`), reversal's with the news and value gaps' part; an
    inactive mechanism has no proxy in the oracle and counts 0.

    The idiosyncratic proxies predict z, but the return holds sigma_i z,
    sigma_i the asset's volatility (`Truth.idio_vol`), independent of the
    proxies: their covariance with it is E sigma times that with z, and
    its variance E sigma^2 times z's, so their ICs shrink by E sigma /
    sqrt(E sigma^2), over this market's assets (about exp(-spread^2 / 2),
    0.92 at the default spread).

    It is an approximation, not the oracle's exact reach. The sum of
    squares is the IC of the best linear combination only if the proxies
    are uncorrelated with each other: reversal's proxy shares the news and
    value gaps with their columns, so their reach overlaps and the sum
    overstates it there. And the oracle weights its proxies for the
    per-period IC's ratio of mean to standard deviation, smooths them, and
    ranks them, none of which the closed form models.

    Args:
        column_ics: Per mechanism, its `column_ic` if it is active, else 0.
        config: Generator parameters.
        idio_vol: Per asset, its volatility multiplier.

    Returns:
        sqrt((1 - factor_share) r^2 (sum of news, value and reversal's
        squares) + factor momentum's square), r = E sigma / sqrt(E sigma^2).
    """
    n = len(idio_vol)
    r2 = (sum(idio_vol) / n) ** 2 / (sum(v * v for v in idio_vol) / n)
    idio = sum(column_ics[k] ** 2 for k in MECHANISMS[:3])
    return math.sqrt(
        (1 - config.factor_share) * r2 * idio + column_ics[MECHANISMS[3]] ** 2
    )


def _draw(u: float, bounds: tuple[float, float]) -> float:
    """The point a uniform draw `u` picks in `bounds`."""
    lo, hi = bounds
    return lo + u * (hi - lo)


def usual_half_life(truth: Truth, name: str) -> float:
    """A mechanism's half-life had it its usual sign: its own, but for a
    reversed news gap, which draws from `wrong_news_half_life`; then the
    point of `news_half_life` its draw picked. Says nothing of the sign, so
    a brief's lookback can be set from it (spec, Decision 40).

    Args:
        truth: The market.
        name: One of `MECHANISMS`.

    Returns:
        The half-life, in periods.
    """
    m = truth.mechanisms[name]
    if name != "news" or m.sign > 0:
        return m.half_life
    lo, hi = truth.config.wrong_news_half_life
    return _draw((m.half_life - lo) / (hi - lo), truth.config.news_half_life)


def ground_truth(seed: int, config: Config) -> Truth:
    """Draws a market's mechanisms, universe and columns from the metadata
    stream, and solves each active mechanism's strength from its column IC.

    The draws, in order: the number of active mechanisms and which; per
    mechanism its column IC, half-life and sign; the columns (`_draw_names`,
    drawn even when `config.names` fixes them); news's and value's
    reliabilities, one per catalogue column; then per asset its industry,
    attention, crowding, log market cap, market beta and volatility; then
    per level and clutter catalogue column, whether in the market or not,
    its industry offsets and size slope (unit normals) and its persistence
    (a uniform); then per mechanism two uniforms for its life
    (`common.draw_life`, a decay levelling off).

    The mechanisms are solved in `MECHANISMS` order, so reversal's strength
    can count the news and value gaps' part of its proxy's IC. Room for
    noise is checked at the strength paths' peak (`_peak_shares`), so it
    holds on every period of every panel.

    Args:
        seed: Non-negative integer seed.
        config: Generator parameters.

    Returns:
        The market's ground truth.

    Raises:
        ValueError: If a crowded, high-attention asset's news closing rate
            reaches 1, no reversal strength reaches its drawn IC with the
            gaps, or the drawn ICs, at the strengths' peak, leave no room for
            noise in some asset's z or for unpredictable factor returns.
    """
    rng = np.random.default_rng(_streams(seed)[0])
    n_active = int(rng.integers(config.active[0], config.active[1] + 1))
    on = {MECHANISMS[j] for j in rng.permutation(len(MECHANISMS))[:n_active].tolist()}
    draws = dict(zip(MECHANISMS, rng.random((len(MECHANISMS), 3)).tolist()))
    drawn = _draw_names(rng, config)
    names = config.names or drawn
    reliability = {
        k: dict(
            zip(
                _observing(k),
                rng.uniform(*config.reliability, len(_observing(k))).tolist(),
            )
        )
        for k in ("news", "value")
    }
    n = config.n_assets
    by_industry = rng.permutation(n).tolist()
    attention = tuple(rng.integers(0, len(config.attention_levels), n).tolist())
    by_crowding = rng.permutation(n).tolist()
    log_cap = tuple(rng.normal(0.0, config.size_spread, n).tolist())
    beta = tuple(rng.normal(1.0, math.sqrt(_MARKET_LOADING_VAR), n).tolist())
    log_vol = rng.standard_normal(n).tolist()
    offset_columns = [k for k, c in CATALOGUE.items() if c.form in ("level", "clutter")]
    offset_normals = rng.standard_normal(
        (len(offset_columns), config.n_industries + 1)
    ).tolist()
    offset_uniforms = rng.random(len(offset_columns)).tolist()
    mix = dict(config.life_mix)
    lives = {
        name: common.draw_life(
            config.n_visible,
            mix.get("decay", 0.0),
            mix.get("death", 0.0),
            mix.get("birth", 0.0),
            config.decay_loss,
            config.event_range,
            u,
            levels_off=True,
        )
        for name, u in zip(MECHANISMS, rng.random((len(MECHANISMS), 2)).tolist())
    }
    spread = config.idio_vol_spread
    # Mean square 1, so the spread leaves the average variance unchanged.
    idio_vol = tuple(math.exp(spread * v - spread**2) for v in log_vol)

    industry = [0] * n
    for j, asset in enumerate(by_industry):
        industry[asset] = j % config.n_industries
    crowded = [False] * n
    for asset in by_crowding[: round(config.crowded_share * n)]:
        crowded[asset] = True
    universe = (attention, tuple(crowded), tuple(industry))

    mechanisms: dict[str, MechanismTruth] = {}
    for name in MECHANISMS:
        mechanisms[name] = _mechanism(
            name,
            name in on,
            draws[name],
            lives[name],
            names,
            reliability,
            universe,
            mechanisms,
            config,
        )
    columns = {name: CATALOGUE[name] for name in (*FIXED, *names)}
    offsets = {}
    for name, normals, u in zip(offset_columns, offset_normals, offset_uniforms):
        if name not in names:
            continue
        if CATALOGUE[name].form == "level":
            offsets[name] = ColumnDraws(
                industry=tuple(_LEVEL_INDUSTRY_SD * v for v in normals[:-1]),
                size=_LEVEL_SIZE_SD * normals[-1],
                persistence=1.0 - mechanisms["value"].rate,
            )
        else:
            offsets[name] = ColumnDraws(
                industry=tuple(_CLUTTER_INDUSTRY_SD * v for v in normals[:-1]),
                size=0.0,
                persistence=_draw(u, _CLUTTER_PERSISTENCE),
            )
    truth = Truth(
        mechanisms=mechanisms,
        attention=attention,
        crowded=tuple(crowded),
        industry=tuple(industry),
        log_cap=log_cap,
        beta=beta,
        idio_vol=idio_vol,
        columns=columns,
        offsets=offsets,
        oracle_ic=oracle_ic(
            {k: m.column_ic if m.on else 0.0 for k, m in mechanisms.items()},
            config,
            idio_vol,
        ),
        seed=seed,
        config=config,
    )
    used = _peak_shares(truth, config)
    worst = max(used.values(), key=lambda shares: sum(shares.values()))
    ic.check_room(max(worst, key=worst.__getitem__), sum(worst.values()))
    return truth


def _mechanism(
    name: str,
    on: bool,
    uniforms: list[float],
    life: Life,
    names: tuple[str, ...],
    reliability: dict[str, dict[str, float]],
    universe: tuple[tuple[int, ...], tuple[bool, ...], tuple[int, ...]],
    earlier: dict[str, MechanismTruth],
    config: Config,
) -> MechanismTruth:
    """One mechanism, its strength solved from its drawn column IC.

    Only an active mechanism of `WRONG_SIGN` can work the wrong way round
    (an inactive one has sign 1, whatever its uniform); wrong-
    sign news draws its half-life from `wrong_news_half_life`. News and
    value: the state IC is the column IC over the proxies' attenuation,
    `column_attenuation`, with news's event columns discounted by
    `news_staleness`. Reversal: the column IC is `reversal_column_ic` with
    the news and value gaps' part (`gap_momentum`), inverted by
    `_reversal_state_ic2`, so its proxy reaches the drawn IC in this
    market; its `own_ic` is the proxy's IC without the gaps. Off, its
    `column_ic` is the gaps' part alone. Factor momentum:
    `_factor_state_ic2` of the column IC over the square root of the
    visible loadings' share (`visible_loading_share`).

    Args:
        name: One of `MECHANISMS`.
        on: Whether it is active.
        uniforms: Uniform draws: its column IC, half-life and sign.
        life: Its life.
        names: The market's drawn columns.
        reliability: News's and value's reliability per catalogue column.
        universe: Per asset its attention level, crowding and industry.
        earlier: The mechanisms before it in `MECHANISMS`, by name; reversal
            reads news and value.
        config: Generator parameters.

    Returns:
        The mechanism.

    Raises:
        ValueError: If a cell's news closing rate reaches 1, an active news
            or value mechanism has no columns, no reversal strength reaches
            its drawn IC with the gaps, or factor momentum's drift,
            at the strength paths' peak, takes all of the factors' share.
    """
    # An inactive mechanism has no direction: off reversal's column IC is
    # then the reach of the proxy -EMA(z) that is built.
    wrong = on and name in WRONG_SIGN and uniforms[2] < config.wrong_sign_prob
    sign = -1.0 if wrong else 1.0
    half_lives = {
        "news": config.news_half_life if sign > 0 else config.wrong_news_half_life,
        "value": config.value_half_life,
        "reversal": config.reversal_half_life,
        "factor_momentum": config.factor_half_life,
    }
    half_life = _draw(uniforms[1], half_lives[name])
    rate = 1.0 - 0.5 ** (1.0 / half_life)
    column_ic = _draw(uniforms[0], dict(config.column_ic)[name]) if on else 0.0
    own_ic = column_ic
    columns = tuple(c for c in _observing(name) if c in names)
    reliabilities = tuple(reliability[name][c] for c in columns)
    attention, crowded, industry = universe
    weights = cells(attention, crowded)
    staleness = 1.0
    if name == "news":
        kappas = tuple(news_kappa(rate, c, config.attention_levels) for c in weights)
        if max(kappas) >= 1:
            raise ValueError(
                f"news: closing rate {max(kappas):.3f} of a cell reaches 1"
            )
        staleness = news_staleness(rate, weights, config)
    strength = state_ic = 0.0
    if on and name in ("news", "value"):
        if not columns:
            raise ValueError(f"{name}: active, but no column observes it")
        state_ic = column_ic / column_attenuation(columns, reliabilities, staleness)
    if name == "news":
        per_u2 = ic.mixture_ic2(kappas, tuple(weights.values()), 1.0, config.news_share)
        strength = sign * state_ic / math.sqrt(per_u2)
    elif name == "value":
        strength = sign * ic.solve_underreaction(state_ic, rate, config.value_share)
    elif name == "reversal":
        phi = 1.0 - rate
        gaps = gap_momentum(earlier["news"], earlier["value"], weights, config, phi)
        if on:
            state_ic = math.sqrt(_reversal_state_ic2(column_ic, phi, sign, gaps))
        else:
            column_ic = reversal_column_ic(0.0, phi, sign, gaps)
        strength = state_ic**2 / ic.pressure_ic2(phi, 1.0, 1.0)
        own_ic = reversal_column_ic(state_ic, phi, sign)
    elif on:
        psi = 1.0 - rate
        loadings = loading_variances(industry, config.n_industries)
        visible = visible_loading_share(loadings)
        drift_share = _factor_state_ic2(
            column_ic / math.sqrt(visible), psi, config.factor_share
        )
        # The factors' noise takes the rest of `factor_share`, equally
        # across factors like the drifts, on every period: the drifts'
        # variance is at most the peak's square times its base.
        peak = _peak(config)
        ic.check_room(name, 1 - config.factor_share + drift_share * peak**2)
        state_ic = math.sqrt(drift_share)
        k = len(loadings)
        strength = drift_share / ic.factor_ic2((psi,) * k, (1.0,) * k, loadings, 1.0)
    return MechanismTruth(
        name=name,
        on=on,
        sign=sign,
        half_life=half_life,
        rate=rate,
        strength=strength,
        state_ic=state_ic,
        column_ic=column_ic,
        own_ic=own_ic,
        columns=columns,
        reliabilities=reliabilities,
        staleness=staleness,
        life=life,
    )


def task_config(variation_seed: int | None, base: Config) -> Config:
    """The varied market of one task (spec, Decision 26).

    Draws the number of assets, visible periods, the columns, the start
    date and the cost, as `synthetic.task_config` does, from `common`'s
    ranges. The columns are set here, not per dataset seed, so the task's
    schema is known before its data is built. The style stays "any".

    Args:
        variation_seed: Non-negative integer seed for the draws; None draws
            nothing and returns `base`.
        base: The parameters that are not drawn.

    Returns:
        The task's generator parameters.
    """
    if variation_seed is None:
        return base
    rng = np.random.default_rng(common.hash_int(16, "variation", variation_seed))
    return dataclasses.replace(
        base,
        n_assets=int(rng.choice(common.ASSETS)),
        n_visible=int(rng.choice(common.VISIBLE)),
        names=_draw_names(rng, base),
        start=common.start(rng),
        # In whole tenths of a basis point, so the prompt can state it.
        cost=round(float(rng.uniform(*common.COST_BP)), 1) * 1e-4,
    )


# Scratch columns of the generator. Per row: the unit-variance shocks drawn
# for the target at that row, the news and value gaps' shocks, the flow
# pressure's and the noise e; the first period's flag. Per period: the
# market volatility's shock and the volatility.
_ETA_NEWS = "_eta_news"
_ETA_VALUE = "_eta_value"
_XI = "_xi"
_NOISE = "_noise"
_FIRST = "_first"
_VOL_SHOCK = "_vol_shock"
_VOL = "_vol"
# Per row, the sum of the shocks drawn for its target, each scaled.
_SHOCKS = "_shocks"
# Per row, the index of its period from the first visible one.
_PERIOD = "_period"

# The hidden states, per row (`Economic.states`): the news and value gaps g
# and g^V, the flow pressure q, all as of the row's timestamp; the
# standardised idiosyncratic return z of the row's target; and the factors'
# predictable part b_i . mu_t of its factor return.
G_NEWS = "_g_news"
G_VALUE = "_g_value"
Q = "_q"
Z = "_z"
DRIFT = "_drift"
STATES = (G_NEWS, G_VALUE, Q, Z, DRIFT)

# A typical company's market capitalisation, the scale of `log_cap`.
_TYPICAL_CAP = 2e9

# Level columns: each one's median, and the standard deviation of its log
# from the value proxy (`_observed`, of unit pooled variance).
_LEVELS = {"book_to_price": 0.6, "earnings_yield": 0.05, "cashflow_yield": 0.08}
_LEVEL_SPREAD = 0.5

# Volume (calibration diagnosis, E): the log of a typical asset's shares
# traded per period at attention multiplier 1; its persistent noise's AR(1)
# coefficient and standard deviation; and the loadings of its log on the
# standardised |r| of the period's return, on the market log-volatility and
# on the standardised |xi| of the period's flow. Persistence, noise and the
# |r| and market-volatility loadings are set so a default market's log volume
# falls inside the real-data ranges of results/economic/realism.json
# (volume_log_sd, acf_log_volume_1, corr_log_volume_abs_ret).
_VOLUME_LOG_BASE = math.log(1e6)
_VOLUME_PERSISTENCE = 0.95
_VOLUME_NOISE_SD = 0.35
_VOLUME_ABS_RETURN = 0.10
_VOLUME_MARKET_VOL = 0.3
_VOLUME_FLOW = 0.2

# News count: the mean stories per period at attention multiplier 1, a
# typical news shock and market volatility; and the loading of its log rate
# on the market log-volatility, so news clusters with volatility.
_NEWS_COUNT_BASE = 2.0
_NEWS_COUNT_MARKET_VOL = 0.5

# Bounded columns: their range, the logit of a typical uncrowded asset's
# value within it, how much crowding adds to the logit, and the logit's
# persistent noise (AR(1) coefficient and standard deviation).
_BOUNDED = {
    "short_interest": (0.0, 0.3, -2.5, 1.5),
    "inst_ownership_change": (-0.05, 0.05, -0.4, 0.8),
}
_BOUNDED_PERSISTENCE = 0.98
_BOUNDED_NOISE_SD = 0.7

# Clutter: each column's map from its latent value (industry offset plus a
# unit-variance AR(1)) to plausible marginals.
_CLUTTER: dict[str, Callable[[pl.Expr], pl.Expr]] = {
    "dividend_yield": lambda x: 0.02 * (0.6 * x).exp(),
    "leverage": lambda x: _logistic(0.8 * x - 0.5),
    "asset_growth": lambda x: 0.06 + 0.12 * x,
    "accruals": lambda x: 0.05 * x,
    "beta_estimate": lambda x: 1.0 + 0.3 * x,
}


def _nu(name: str) -> str:
    """The per-row unit-normal noise column of catalogue column `name`."""
    return f"_nu_{name}"


def _noisy(names: Sequence[str]) -> tuple[str, ...]:
    """The columns built from their own noise draws, in catalogue order: the
    drawn columns, with volume in place of turnover, which is volume over
    market cap.

    Args:
        names: A market's columns.

    Returns:
        The column names.
    """
    wanted = {"volume" if name == "turnover" else name for name in names}
    return tuple(n for n in CATALOGUE if n in wanted and n not in FIXED)


def _zeta(k: int) -> str:
    """The per-period shock column of factor k's drift."""
    return f"_zeta{k}"


def _eps(k: int) -> str:
    """The per-period unit-variance noise column of factor k's return."""
    return f"_eps{k}"


def mu(k: int) -> str:
    """The per-period column of factor k's drift mu_k (`Economic.factors`)."""
    return f"_mu{k}"


def factor(k: int) -> str:
    """The per-period column of factor k's return F_k (`Economic.factors`)."""
    return f"_F{k}"


def n_factors(config: Config) -> int:
    """The market, one factor per industry, and size."""
    return config.n_industries + 2


def path(name: str) -> str:
    """The per-period column of mechanism `name`'s strength path m(t)
    (`Economic.factors`)."""
    return f"_m_{name}"


def noise_share(j: int) -> str:
    """The per-period column of the noise share in z of the assets of the
    j-th cell, in `cells` order (`Economic.factors`)."""
    return f"_noise_share{j}"


def _innovation_sd(j: int) -> str:
    """The per-period column of the standard deviation of the shocks drawn
    for z of the assets of the j-th cell."""
    return f"_innovation_sd{j}"


def _drift_shock(name: str) -> str:
    """The per-period shock column of mechanism `name`'s strength drift."""
    return f"_drift_shock_{name}"


def industry_names(config: Config) -> tuple[str, ...]:
    """The categories of the `industry` column, in industry order."""
    return tuple(f"industry_{k:02d}" for k in range(config.n_industries))


@dataclasses.dataclass(frozen=True)
class Economic:
    """A simulated economic market with its ground truth.

    Attributes:
        seed: The seed it was built from.
        panel: The data: visible periods, then hidden ones if requested. Its
            features are `Truth.columns`.
        truth: Ground truth for the seed.
        hidden_start: First hidden timestamp, or None if the panel holds only
            the visible periods.
        innovation: Per row, the shocks drawn for its target, divided by
            their standard deviation for its asset and period, in column
            `INNOVATION`;
            keyed by timestamp and asset in panel order. Kept out of the
            panel so it cannot reach agent code.
        states: Per row, the hidden states `STATES`, keyed like
            `innovation`. Never in the panel.
        factors: Per timestamp, the market volatility `_vol`, each factor's
            drift (`mu`) and return (`factor`), the factors ordered as
            `loading_variances` orders them; and, if any mechanism's strength
            moves (`moving`), each moving mechanism's path (`path`) and its
            previous period's, and each cell's noise share in z
            (`noise_share`) and shocks' standard deviation. Never in the
            panel.
    """

    seed: int
    panel: Panel
    truth: Truth
    hidden_start: dt.date | None
    innovation: pl.DataFrame
    states: pl.DataFrame
    factors: pl.DataFrame


def generate(seed: int, config: Config, hidden: bool = False) -> Economic:
    """Builds the panel for a seed.

    The standardised idiosyncratic return of asset i from t to t + 1 is

        z = kappa_i g_t + (a + kappa_i u) eta_{t+1}
            + kappa_V g^V_t + (a_V + kappa_V u_V) eta^V_{t+1}
            + xi_{t+1} - sign (1 - phi) q_t + sqrt(noise_i) e_{t+1},

    a = 1 - u, with Var eta = `news_share`, Var eta^V = `value_share`, and
    the gaps g_t = (1 - kappa_i) (g_{t-1} + u eta_t) (spec, "The market");
    the flow pressure q_t = phi q_{t-1} + xi_t, Var xi = sigma_xi_i^2
    (`pressure_variances`), whose predictable part flips with a wrong sign;
    and Student t noise e taking each asset's `noise_shares`, so Var z = 1.
    Each state is an AR(1) per asset started in its stationary law. The
    target is then

        fwd_return = return_vol * vol_t * (sqrt(1 - factor_share) sigma_i z
                                           + b_i . F_{t+1}),

    with market volatility vol_t, per-asset volatility sigma_i, loadings b_i
    on the market (`Truth.beta`), the industries (one-hot) and size
    (`SIZE_LOADING_SD` times the standardised log market cap), and factor
    returns F_{k,t+1} = mu_{k,t} + eps_{k,t+1}, mu_k an AR(1) with
    persistence psi. The drifts'
    and the noises' variances are equal across factors and together make
    the factors' cross-sectional variance share `factor_share`. `ret` at t
    is the same asset's target at the previous timestamp. The features are
    the market's columns, built from the states as `_features` describes.

    Each active mechanism's strength follows its path m(t) (spec, "The
    market"; market rulings, amendments 4 and 6): `common.weight_path` of
    its life (a decay levels off at its floor) and drift, clipped to [0,
    `strength_cap`]. News and value: u_t = u m_t, so the shock's coefficient is a_t + kappa u_t, a_t = 1 - u_t, and
    the gap's next shock is u_t eta. Reversal: sigma_xi_i m_t. Factor
    momentum: the drift shocks' standard deviation times m_t. After a death
    the gaps still close. Each state starts stationary at its first
    period's strength. The noise takes what the mechanisms leave of z's
    variance on each period (`_parts`), so Var z = 1 on every period; the
    factors' noise likewise of `factor_share`. Columns keep the noise of the
    base strength: a fading mechanism's columns keep their noise and lose
    their signal. Volume and news_count carry no return signal: they follow
    the size of the period's return and shocks and the market volatility
    (`_features`).

    Args:
        seed: Non-negative integer seed.
        config: Generator parameters.
        hidden: Whether to append the hidden periods after the visible ones.

    Returns:
        The panel, its ground truth and its hidden states.
    """
    truth = ground_truth(seed, config)
    rows, periods, starts, phases = _seeded_draws(seed, config, truth, hidden)
    full, factors = _build(rows, periods, starts, phases, config, truth)
    panel = _panel(full, config, truth)
    keys = (panel.schema.timestamp, panel.schema.asset)
    hidden_start = panel.timestamps[config.n_visible] if hidden else None
    return Economic(
        seed=seed,
        panel=panel,
        truth=truth,
        hidden_start=hidden_start,
        innovation=full.select(*keys, INNOVATION),
        states=full.select(*keys, *STATES),
        factors=factors,
    )


def redraw(seed: int, config: Config, cut: Any, redraw_seed: int) -> Panel:
    """The hidden panel of a seed with the same past and a fresh future.

    Every random draw of a timestamp after `cut` is replaced by a fresh one
    from `redraw_seed`, and so are the target's own shocks at `cut`: the
    news and value shocks eta and eta^V, the flow shock xi, the noise e and
    the factors' return noises eps_k. Every other draw at or before `cut`
    is kept: the columns' noises, the factors' drift shocks, the market
    volatility shock and the strength drift. So are the market (`Truth`),
    the states' starts and the report schedule, which are not draws of a
    timestamp: report dates stay where they were, so the redrawn panel's
    null pattern is the original's. Every recursion is causal and a
    period's columns use only the states and the shocks before it, so the
    columns and `ret` up to `cut` are unchanged; the target at `cut`
    changes.

    Code that learns `redraw_seed` could tell a redrawn panel from the
    original, so only trusted code calls this, with a seed derived like
    `check_seed`.

    Args:
        seed: Dataset seed.
        config: Generator parameters.
        cut: A timestamp of the panel, or any value comparable with them.
        redraw_seed: Non-negative integer seed for the fresh draws.

    Returns:
        A panel with the keys, row order and schema of
        `hidden_data(seed, config).panel`.
    """
    truth = ground_truth(seed, config)
    rows, periods, starts, phases = _seeded_draws(seed, config, truth, hidden=True)
    # Children of a SeedSequence made here and used once, so no other call
    # spawns from them (`_starts`).
    fresh, fresh_drift = np.random.SeedSequence([seed, redraw_seed]).spawn(2)
    fresh_rows, fresh_periods = _draws(
        fresh,
        fresh_drift,
        config,
        0,
        config.n_visible + config.n_hidden,
        _noisy(tuple(truth.columns)),
    )
    ts, asset = config.schema.timestamp, config.schema.asset
    # The shocks in the target at t, which nothing known at t determines.
    target_shocks = {
        _ETA_NEWS,
        _ETA_VALUE,
        _XI,
        _NOISE,
        *(_eps(k) for k in range(n_factors(config))),
    }
    rows = common.splice(rows, fresh_rows, (ts, asset), cut, target_shocks)
    periods = common.splice(periods, fresh_periods, (ts,), cut, target_shocks)
    full, _ = _build(rows, periods, starts, phases, config, truth)
    return _panel(full, config, truth)


def visible_data(seed: int, config: Config) -> EvalData:
    """Backtest data: the visible periods only.

    Args:
        seed: Dataset seed.
        config: Generator parameters.

    Returns:
        The visible panel, scored after the walk-forward warm-up.
    """
    return EvalData(
        generate(seed, config).panel,
        cost=config.cost,
        periods_per_year=config.periods_per_year,
    )


def hidden_data(seed: int, config: Config, idea: str | None = None) -> EvalData:
    """Scoring data: visible then hidden periods, scored on the hidden ones.

    The market plants no leak, so no column is a suspect.

    Args:
        seed: Dataset seed.
        config: Generator parameters.
        idea: The mechanism of the task's brief, or None. Its proxy, built
            as the oracle builds it (`proxy_code`), in the idea's usual
            direction whatever the market's sign, is the reference `IDEA`.

    Returns:
        The full panel, the first hidden timestamp, a seed for the checks
        derived from `seed`, the target's shocks (`Economic.innovation`),
        the redraw of its future, and the idea's reference.
    """
    market = generate(seed, config, hidden=True)
    references = None
    if idea is not None:
        code = proxy_code(market.truth, market.panel.schema, [idea])
        references = (
            compile_alpha(code)()
            .features(market.panel.observable)
            .select(pl.col(oracle_column(idea)).cast(pl.Float64).alias(IDEA))
        )
    return EvalData(
        market.panel,
        market.hidden_start,
        # As secret as the dataset seed it is derived from.
        check_seed=common.hash_int(8, "checks", seed),
        cost=config.cost,
        periods_per_year=config.periods_per_year,
        innovation=market.innovation,
        redraw=functools.partial(redraw, seed, config),
        references=references,
    )


def _seeded_draws(
    seed: int, config: Config, truth: Truth, hidden: bool
) -> tuple[pl.DataFrame, pl.DataFrame, np.ndarray, list[int]]:
    """The seed's draws: of the visible periods, then of the hidden ones if
    `hidden`, each from its own stream; the states' starts and the report
    schedule.

    Args:
        seed: Dataset seed.
        config: Generator parameters.
        truth: The seed's market.
        hidden: Whether to draw the hidden periods too.

    Returns:
        Per-row and per-period draws, as `_draws` gives them, `_starts` and
        `_report_phases`.
    """
    streams = _streams(seed)
    noisy = _noisy(tuple(truth.columns))
    drift = streams[3].spawn(2)
    parts = [_draws(streams[1], drift[0], config, 0, config.n_visible, noisy)]
    if hidden:
        parts.append(
            _draws(
                streams[2], drift[1], config, config.n_visible, config.n_hidden, noisy
            )
        )
    rows = pl.concat([p[0] for p in parts], rechunk=False)
    periods = pl.concat([p[1] for p in parts], rechunk=False)
    starts = _starts(streams[1], config)
    phases = _report_phases(streams[4], config)
    return rows, periods, starts, phases


def _panel(full: pl.DataFrame, config: Config, truth: Truth) -> Panel:
    """The panel of `_build`'s rows: the keys, `Truth.columns`, `ret` and
    the target."""
    schema = dataclasses.replace(config.schema, features=tuple(truth.columns))
    return Panel(
        full.select(
            schema.timestamp, schema.asset, *schema.features, schema.ret, schema.target
        ),
        schema,
    )


def _starts(stream: np.random.SeedSequence, config: Config) -> np.ndarray:
    """Unit normals that start the news gap, the value gap and the flow
    pressure of each asset in their stationary laws, one row per state.

    Drawn from a child of the visible stream, so the visible periods' draws
    are those of a market without them. `spawn` advances the stream's
    count of children, so a second call on the same SeedSequence object
    draws other starts: call it once per stream object.
    """
    rng = np.random.default_rng(stream.spawn(1)[0])
    return rng.standard_normal((3, config.n_assets), dtype=np.float32)


def _report_phases(stream: np.random.SeedSequence, config: Config) -> list[int]:
    """Each asset's first report period, uniform on 0..report_every - 1; it
    reports every `report_every` periods from then on.

    Drawn from the events stream alone, so the schedule does not depend on
    the visible or hidden draws, and `redraw` keeps it.
    """
    rng = np.random.default_rng(stream)
    return rng.integers(0, config.report_every, config.n_assets).tolist()


def _draws(
    stream: np.random.SeedSequence,
    drift_stream: np.random.SeedSequence,
    config: Config,
    offset: int,
    n_periods: int,
    noisy: tuple[str, ...],
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """The random draws of one contiguous run of periods.

    Per row, the shocks of its target: eta, eta^V and xi (unit normals) and
    e (unit-variance Student t). Per period: each factor's drift shock
    (normal) and return noise (Student t), and the market volatility shock.
    Then per row, one unit normal per column of `noisy`, drawn last so the
    draws before are those of a market without columns.

    Args:
        stream: Stream of the draws.
        drift_stream: Stream of the strength drift shocks, one per mechanism
            and period, drawn only if `config.drift_sd` is positive.
            Separate, so markets without drift keep every other draw.
        config: Generator parameters.
        offset: Index of the first period.
        n_periods: Periods to draw.
        noisy: The columns that draw their own noise (`_noisy`).

    Returns:
        Per-row draws with the (timestamp, asset) keys, and per-period draws
        with the timestamp.
    """
    rng = np.random.default_rng(stream)
    n_rows = n_periods * config.n_assets
    k = n_factors(config)
    normals = rng.standard_normal((3, n_rows), dtype=np.float32)
    noise = common.unit_noise(rng, config.tail_df, (1, n_rows))
    zetas = rng.standard_normal((k, n_periods))
    eps = common.unit_noise(rng, config.tail_df, (k, n_periods))
    vol_shocks = rng.standard_normal((1, n_periods))
    nus = rng.standard_normal((len(noisy), n_rows), dtype=np.float32)
    keys = common.keys(
        config.schema, config.start, config.bar, config.n_assets, offset, n_periods
    )
    rows = (
        keys.hstack(common.columns([_ETA_NEWS, _ETA_VALUE, _XI], normals))
        .hstack(common.columns([_NOISE], noise))
        .hstack(common.columns([_nu(name) for name in noisy], nus))
    )
    periods = (
        keys.select(config.schema.timestamp)
        .unique(maintain_order=True)
        .hstack(common.columns([_zeta(j) for j in range(k)], zetas))
        .hstack(common.columns([_eps(j) for j in range(k)], eps))
        .hstack(common.columns([_VOL_SHOCK], vol_shocks))
    )
    if config.drift_sd > 0:
        shocks = np.random.default_rng(drift_stream).standard_normal(
            (len(MECHANISMS), n_periods)
        )
        names = [_drift_shock(name) for name in MECHANISMS]
        periods = periods.hstack(common.columns(names, shocks))
    return rows, periods


def _per_asset(values: Sequence[float], asset: str) -> pl.Expr:
    """A per-asset constant, matched to rows by the asset's position. Small
    integers, such as an index, are exact."""
    return pl.lit(pl.Series(values, dtype=pl.Float64)).gather(
        pl.col(asset).to_physical()
    )


def _lag(shock: str) -> str:
    """The scratch column of a shock lagged by one period (`_lagged`)."""
    return f"_lag{shock}"


def _lagged(shock: str, start: np.ndarray, asset: str, n_assets: int) -> pl.Expr:
    """The shock of the previous period of the same asset, and on the first
    period the asset's `start`.

    Rows are timestamp-major with every asset in every period, so the
    previous period's row is exactly `n_assets` rows back.
    """
    return (
        pl.when(pl.col(_FIRST))
        .then(_per_asset(start.tolist(), asset))
        .otherwise(pl.col(shock).shift(n_assets))
    )


def _gap(lagged: pl.Expr, kappa: float, u: float, share: float, asset: str) -> pl.Expr:
    """A gap g_t = (1 - kappa) (g_{t-1} + u eta_t), Var eta = share, from
    the unit-variance lagged shocks `lagged` (the start on the first period).

    As c times a unit-variance AR(1) x with phi = 1 - kappa driven by them:
    c sqrt(1 - phi^2) = (1 - kappa) u sqrt(share), and c^2 is the
    stationary `gap_variance`, which x's start gives.
    """
    c = (1 - kappa) * u * math.sqrt(share / (kappa * (2 - kappa)))
    return c * common.ar1(lagged, 1 - kappa, pl.col(_FIRST)).over(asset)


def _asset_terms(truth: Truth, config: Config) -> dict[str, list[float]]:
    """Per asset, its coefficients in z and the return at the base strengths.

    Returns:
        By name, one value per asset: `kappa` (news closing rate),
        `pressure_sd` sigma_xi_i, `noise_sd` sqrt(noise_i), `innovation_sd`
        the standard deviation of the shocks drawn for z, `cell` the index of
        its cell in `cells` order, `size` the standardised log market cap.
    """
    levels = config.attention_levels
    news = truth.mechanisms["news"]
    asset_cells = list(zip(truth.attention, truth.crowded))
    order = list(cells(truth.attention, truth.crowded))
    noise = noise_shares(truth, config)
    pressure = pressure_variances(truth, config)
    parts = _parts(truth, config, lambda *_: 1.0, lambda _: 1.0)
    innovation_var = {c: 1 - sum(p for p, _ in v.values()) for c, v in parts.items()}
    mean = sum(truth.log_cap) / len(truth.log_cap)
    sd = math.sqrt(sum((v - mean) ** 2 for v in truth.log_cap) / len(truth.log_cap))
    return {
        "kappa": [news_kappa(news.rate, c, levels) for c in asset_cells],
        "pressure_sd": [math.sqrt(pressure[c]) for c in asset_cells],
        "noise_sd": [math.sqrt(noise[c]) for c in asset_cells],
        "innovation_sd": [math.sqrt(innovation_var[c]) for c in asset_cells],
        "cell": [order.index(c) for c in asset_cells],
        "size": [(v - mean) / sd for v in truth.log_cap],
    }


def _held(m: pl.Expr, phi: float) -> pl.Expr:
    """A state's variance along a strength path, relative to its stationary
    variance V at the base strength.

    For x_t = phi x_{t-1} + m_t e_t, Var x_t / V = phi^2 Var x_{t-1} / V
    + (1 - phi^2) m_t^2, V = Var e / (1 - phi^2): an exponentially weighted
    mean of m^2, started at m_0^2 since the state starts stationary at its
    first strength. A gap, x_t = phi (x_{t-1} + m_t e_t), has the same
    ratio.

    Args:
        m: Per period, the path's value scaling that period's shock.
        phi: The state's AR(1) coefficient.

    Returns:
        The ratio per period.
    """
    return (m * m).ewm_mean(alpha=1 - phi**2, adjust=False)


def _period_states(
    periods: pl.DataFrame,
    config: Config,
    truth: Truth,
    paths: dict[str, float] | None = None,
) -> pl.LazyFrame:
    """Per period: `Economic.factors` and the period's index `_PERIOD`.

    A gap's or the pressure's shock enters its state a period after it is
    drawn, so the state is driven by the previous period's path
    (`_lag(path)`, the first period's own on the first). A factor's drift
    of a period uses that period's shock times that period's path, so the
    first period's drift is stationary at the first strength and a factor
    return at t carries the drift known at t. Each drift has variance
    strength / (1 - psi^2) times `_held`; each factor noise takes an equal
    part of what `factor_share` leaves.

    Args:
        periods: Per-period draws with the timestamp, from the first visible
            period.
        config: Generator parameters.
        truth: The market.
        paths: Per moving mechanism, a constant its path is held at, in
            place of its life and drift (`twin`); None for the paths.

    Returns:
        Per period: the timestamp, `_PERIOD`, the market volatility, the
        moving mechanisms' paths and lagged paths, each factor's drift and
        return, and, if any mechanism moves, each cell's noise share and
        shocks' standard deviation.
    """
    ts = config.schema.timestamp
    first = pl.col(ts) == pl.col(ts).first()
    log_vol = common.ar1(pl.col(_VOL_SHOCK), config.vol_persistence, first)
    vov = config.vol_of_vol
    names = moving(truth, config)
    momentum = truth.mechanisms["factor_momentum"]
    psi = 1 - momentum.rate
    loadings = loading_variances(truth.industry, config.n_industries)
    k = len(loadings)
    drift_share = ic.factor_ic2((psi,) * k, (momentum.strength,) * k, loadings, 1.0)
    mu_sd = math.sqrt(momentum.strength / (1 - psi**2))
    zetas = [pl.col(_zeta(j)) for j in range(k)]
    drift_held: Share = drift_share
    if "factor_momentum" in names:
        scale = pl.col(path("factor_momentum"))
        zetas = [zeta * scale for zeta in zetas]
        drift_held = drift_share * _held(scale, psi)
    # Times the reciprocal, not divided by the number: with the division,
    # the visible and hidden builds differed in the last bit at period 75
    # of `test_paths_keep_the_prefix_property`, breaking the exact prefix
    # (observed with polars 2.1; cause not isolated).
    eps_sd = ((pl.lit(config.factor_share) - drift_held) * (1 / sum(loadings))).sqrt()

    def held(name: str, phi: float) -> Share:
        return _held(pl.col(_lag(path(name))), phi) if name in names else 1.0

    def now(name: str) -> Share:
        return pl.col(path(name)) if name in names else 1.0

    def strength(name: str) -> pl.Expr:
        if paths is not None:
            return pl.lit(paths[name], dtype=pl.Float64)
        return common.weight_path(
            truth.mechanisms[name].life,
            pl.col(_drift_shock(name)),
            pl.col(_PERIOD),
            ts,
            config.drift_sd,
            config.drift_persistence,
        ).clip(0.0, config.strength_cap)

    per_cell = []
    if names:
        for j, shares in enumerate(_parts(truth, config, held, now).values()):
            innovation_var = pl.lit(1.0) - sum(p for p, _ in shares.values())
            per_cell += [
                (innovation_var - sum(q for _, q in shares.values())).alias(
                    noise_share(j)
                ),
                innovation_var.sqrt().alias(_innovation_sd(j)),
            ]
    return (
        periods.lazy()
        .with_columns(pl.int_range(pl.len(), dtype=pl.UInt32).alias(_PERIOD))
        .with_columns(strength(name).alias(path(name)) for name in names)
        .with_columns(
            pl.when(first)
            .then(pl.col(path(name)))
            .otherwise(pl.col(path(name)).shift(1))
            .alias(_lag(path(name)))
            for name in names
        )
        .select(
            ts,
            _PERIOD,
            (vov * log_vol - vov**2 / 2.0).exp().alias(_VOL),
            *(pl.col(path(name), _lag(path(name))) for name in names),
            *(
                (mu_sd * common.ar1(zeta, psi, first)).alias(mu(j))
                for j, zeta in enumerate(zetas)
            ),
            *(pl.col(_eps(j)) for j in range(k)),
            *per_cell,
        )
        .with_columns(
            (pl.col(mu(j)) + eps_sd * pl.col(_eps(j))).alias(factor(j))
            for j in range(k)
        )
        .drop([_eps(j) for j in range(k)])
    )


def _pick(options: Sequence[pl.Expr], index: pl.Expr) -> pl.Expr:
    """Per row, the option its index picks, as a `pl.when` chain.

    Args:
        options: The expressions to pick from, in index order.
        index: Per row, an index into `options`.

    Returns:
        The picked expression; null where the index is out of range.
    """
    out = pl.when(index == 0).then(options[0])
    for j, option in enumerate(options[1:], start=1):
        out = out.when(index == j).then(option)
    return out


def _by_cell(column: Callable[[int], str], cell: pl.Expr, n_cells: int) -> pl.Expr:
    """Per row, the per-period column of its asset's cell.

    Args:
        column: The column's name for each cell index.
        cell: Per row, its asset's cell index, in `cells` order.
        n_cells: Number of cells.

    Returns:
        `column(j)` of the row's cell j.
    """
    return _pick([pl.col(column(j)) for j in range(n_cells)], cell)


def _loaded(
    column: Callable[[int], str], truth: Truth, size: list[float], config: Config
) -> pl.Expr:
    """b_i . X_t over the per-period factor columns `column(k)`, ordered as
    `loading_variances` orders them: the asset's market beta times the
    market's, its own industry's, and its size loading, `SIZE_LOADING_SD`
    times its standardised log market cap `size`, times size's."""
    asset = config.schema.asset
    n = config.n_industries
    industry = _per_asset(truth.industry, asset)
    own = _pick([pl.col(column(1 + j)) for j in range(n)], industry)
    return pl.sum_horizontal(
        _per_asset(truth.beta, asset) * pl.col(column(0)),
        own,
        _per_asset([SIZE_LOADING_SD * v for v in size], asset)
        * pl.col(column(n + 1)),
    )


def _logistic(x: pl.Expr) -> pl.Expr:
    """1 / (1 + exp(-x))."""
    return 1.0 / (1.0 + (-x).exp())


def _abs_standardised(x: pl.Expr) -> pl.Expr:
    """|x| of a unit normal x, shifted and scaled to mean 0, variance 1."""
    return (x.abs() - math.sqrt(2 / math.pi)) / math.sqrt(1 - 2 / math.pi)


def _observed(
    signal: pl.Expr,
    noise: pl.Expr,
    m: MechanismTruth,
    predictable: list[float],
    reliability: float,
    asset: str,
) -> pl.Expr:
    """A proxy of mechanism `m`'s predictable term `signal`, of pooled
    variance 1 (market rulings, amendment 3).

    Per asset, sign * (signal + nu), nu of variance predictable_i (1 - R) / R,
    so its correlation with the predictable term is sqrt(R) on every asset
    and, pooled, the proxy's IC is sqrt(R) times the state IC; divided by
    sqrt(E_i predictable_i / R) = state_ic / sqrt(R). The sign makes a
    wrong-sign mechanism's columns predict the wrong way round (the column
    follows the news or the mispricing; the price over- or under-reacts to
    it). An inactive mechanism's proxy is its noise alone.

    Args:
        signal: The predictable term per row.
        noise: Unit-variance noise per row, independent of every other
            column's.
        m: The mechanism.
        predictable: Per asset, the predictable term's variance; their mean
            is `m.state_ic` squared.
        reliability: The column's reliability R.
        asset: The asset column.

    Returns:
        The proxy.
    """
    if not m.on:
        return noise
    sd = [math.sqrt((1 - reliability) * v / reliability) for v in predictable]
    scale = m.sign * math.sqrt(reliability) / m.state_ic
    return scale * (signal + _per_asset(sd, asset) * noise)


def _features(
    truth: Truth, config: Config, terms: dict[str, list[float]], phases: list[int]
) -> list[pl.Expr]:
    """The columns built from their own noise (`_noisy`), Float32.

    By form:
    - ema (`analyst_revisions`): the news proxy (`_observed`) of kappa_i
      g_t, which is 1 - kappa_i times the EMA, with weight kappa_i, of the
      news shocks' unpriced parts u eta; its noise is an AR(1) with news's
      persistence 1 - kappa (no lag: one would break the closed form when
      kappa varies by cell).
    - event (`earnings_surprise`, `guidance_change`): on report dates, a
      snapshot of the news proxy with white noise; null otherwise and
      before the asset's first report (`_report_phases`). Forward-filled,
      it ages (`news_staleness`).
    - level (valuations): exp of the column's log median, its industry
      offset, its size slope times the standardised log cap, and
      `_LEVEL_SPREAD` times the value proxy, whose noise is an AR(1) with
      the value gap's persistence. The reliability is that of the log less
      its industry and size offsets.
    - volume: exp of `_VOLUME_LOG_BASE`, the log of the attention
      multiplier, a persistent unit noise (AR(1) `_VOLUME_PERSISTENCE`)
      times `_VOLUME_NOISE_SD`, and the period's return, the one in `ret`:
      `_VOLUME_ABS_RETURN` times the standardised |r| of the return over
      `return_vol` (every shock, the factors' and the volatilities'
      included, so volume follows |r|), `_VOLUME_MARKET_VOL` times the
      market log-volatility (volume clusters with volatility) and
      `_VOLUME_FLOW` times the standardised |xi| of its flow; on the first
      period, which has no return, |r| at its mean and its own volatility.
      All of these are known when `ret` is, so the column stays causal.
      (Turnover is volume over market cap, built after.)
    - count (`news_count`): with lambda = `_NEWS_COUNT_BASE` times the
      attention multiplier times exp(0.5 standardised |eta| +
      `_NEWS_COUNT_MARKET_VOL` market log-volatility), both of the period's
      return, lambda + sqrt(lambda) times its noise, rounded and floored
      at 0.
    - bounded: the logistic of a base, a shift if crowded and a persistent
      noise, mapped into the column's range (`_BOUNDED`).
    - clutter: `_CLUTTER`'s map of the industry offset plus a unit-variance
      AR(1) of the drawn persistence; no link to returns.

    Args:
        truth: The market.
        config: Generator parameters.
        terms: `_asset_terms`.
        phases: `_report_phases`.

    Returns:
        One expression per column, aliased with its name.
    """
    asset = config.schema.asset
    first = pl.col(_FIRST)
    news, value = truth.mechanisms["news"], truth.mechanisms["value"]
    reliability = dict(
        zip(
            (*news.columns, *value.columns), (*news.reliabilities, *value.reliabilities)
        )
    )
    news_var = [
        k**2 * ic.gap_variance(k, news.strength, config.news_share)
        for k in terms["kappa"]
    ]
    value_var = [value.state_ic**2] * config.n_assets
    news_signal = _per_asset(terms["kappa"], asset) * pl.col(G_NEWS)
    value_signal = value.rate * pl.col(G_VALUE)
    levels = [config.attention_levels[a] for a in truth.attention]
    log_level = _per_asset([math.log(v) for v in levels], asset)
    every = config.report_every
    phase = _per_asset(phases, asset).cast(pl.Int64)
    report = (pl.col(_PERIOD) + every - phase) % every == 0
    # The period's return, `ret`, is the asset's previous target: over
    # `return_vol`, and the market log-volatility it was drawn with.
    n = config.n_assets
    period_return = pl.col(config.schema.target).shift(n) / config.return_vol
    abs_return = _abs_standardised(period_return).fill_null(0.0)
    log_vol = pl.col(_VOL).log()
    market_vol = log_vol.shift(n).fill_null(log_vol)

    def persistent(name: str, phi: float) -> pl.Expr:
        return common.ar1(pl.col(_nu(name)), phi, first).over(asset)

    def by_industry(offsets: tuple[float, ...]) -> pl.Expr:
        return _per_asset([offsets[j] for j in truth.industry], asset)

    out = {}
    for name in _noisy(tuple(truth.columns)):
        form = CATALOGUE[name].form
        if form == "ema":
            out[name] = _observed(
                news_signal,
                persistent(name, 1 - news.rate),
                news,
                news_var,
                reliability[name],
                asset,
            )
        elif form == "event":
            snapshot = _observed(
                news_signal, pl.col(_nu(name)), news, news_var, reliability[name], asset
            )
            out[name] = pl.when(report).then(snapshot)
        elif form == "level":
            draws = truth.offsets[name]
            proxy = _observed(
                value_signal,
                persistent(name, draws.persistence),
                value,
                value_var,
                reliability[name],
                asset,
            )
            out[name] = (
                math.log(_LEVELS[name])
                + by_industry(draws.industry)
                + draws.size * _per_asset(terms["size"], asset)
                + _LEVEL_SPREAD * proxy
            ).exp()
        elif form == "volume":
            out[name] = (
                _VOLUME_LOG_BASE
                + log_level
                + _VOLUME_NOISE_SD * persistent(name, _VOLUME_PERSISTENCE)
                + _VOLUME_ABS_RETURN * abs_return
                + _VOLUME_MARKET_VOL * market_vol
                + _VOLUME_FLOW * _abs_standardised(pl.col(_lag(_XI)))
            ).exp()
        elif form == "count":
            rate = (
                _NEWS_COUNT_BASE
                * log_level.exp()
                * (
                    0.5 * _abs_standardised(pl.col(_lag(_ETA_NEWS)))
                    + _NEWS_COUNT_MARKET_VOL * market_vol
                ).exp()
            )
            out[name] = (rate + rate.sqrt() * pl.col(_nu(name))).round().clip(0.0)
        elif form == "bounded":
            lo, hi, base, shift = _BOUNDED[name]
            crowded = _per_asset([float(c) for c in truth.crowded], asset)
            logit = (
                base
                + shift * crowded
                + _BOUNDED_NOISE_SD * persistent(name, _BOUNDED_PERSISTENCE)
            )
            out[name] = lo + (hi - lo) * _logistic(logit)
        else:
            draws = truth.offsets[name]
            latent = by_industry(draws.industry) + persistent(name, draws.persistence)
            out[name] = _CLUTTER[name](latent)
    return [expr.cast(pl.Float32).alias(name) for name, expr in out.items()]


def _build(
    rows: pl.DataFrame,
    periods: pl.DataFrame,
    starts: np.ndarray,
    phases: list[int],
    config: Config,
    truth: Truth,
    paths: dict[str, float] | None = None,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """The panel's columns, the innovation and the states, from the draws.

    Args:
        rows: Per-row draws with the (timestamp, asset) keys, timestamp-major
            with every asset in every period, from the first visible period.
        periods: Per-period draws with the timestamp.
        starts: `_starts`.
        phases: `_report_phases`.
        config: Generator parameters.
        truth: The market.
        paths: Constant strength paths (`_period_states`); None for the
            mechanisms' own.

    Returns:
        Per row: the keys, `Truth.columns`, `ret`, the target, `INNOVATION`
        and `STATES`; per period: `Economic.factors`.

    Raises:
        ValueError: If `rows` is not every asset in every period of
            `periods`: the lags shift by `n_assets` rows.
    """
    schema = config.schema
    ts, asset = schema.timestamp, schema.asset
    n = config.n_assets
    if rows.height != periods.height * n:
        raise ValueError(
            "rows must hold every asset in every period: got"
            f" {rows.height} rows for {periods.height} periods of {n} assets"
        )
    news, value, reversal, momentum = (truth.mechanisms[k] for k in MECHANISMS)
    terms = _asset_terms(truth, config)
    per_period = _period_states(periods, config, truth, paths).collect()
    names = moving(truth, config)

    def driven(shock: str, name: str) -> pl.Expr:
        # A state's lagged unit shock, times the path of the period it was
        # drawn in.
        lagged = pl.col(_lag(shock))
        return lagged * pl.col(_lag(path(name))) if name in names else lagged

    def now(name: str) -> pl.Expr | float:
        return pl.col(path(name)) if name in names else 1.0

    # The news gap: one AR(1) per distinct closing rate, picked per asset.
    rates = sorted(set(terms["kappa"]))
    group = _per_asset([rates.index(r) for r in terms["kappa"]], asset)
    g_news = pl.lit(0.0)
    if news.strength != 0:
        gaps = [
            _gap(driven(_ETA_NEWS, "news"), r, news.strength, config.news_share, asset)
            for r in rates
        ]
        g_news = _pick(gaps, group)
    g_value = pl.lit(0.0)
    if value.strength != 0:
        g_value = _gap(
            driven(_ETA_VALUE, "value"),
            value.rate,
            value.strength,
            config.value_share,
            asset,
        )
    # sigma_xi_i times the unit-shock pressure q~_t = phi q~_{t-1} + xi~_{t-1}.
    phi = 1 - reversal.rate
    pressure_sd = _per_asset(terms["pressure_sd"], asset)
    q = pl.lit(0.0)
    if reversal.strength != 0:
        unit = common.ar1(driven(_XI, "reversal"), phi, pl.col(_FIRST)).over(asset)
        # Times the reciprocal, as `_period_states` does.
        q = pressure_sd * unit * (1 / math.sqrt(1 - phi**2))

    # The shocks' coefficients: a_t + kappa u_t = 1 - (1 - kappa) u m_t.
    kappa = _per_asset(terms["kappa"], asset)
    news_shock = math.sqrt(config.news_share) * (
        1 - (1 - kappa) * news.strength * now("news")
    )
    value_shock = math.sqrt(config.value_share) * (
        1 - (1 - value.rate) * value.strength * now("value")
    )
    noise_sd = _per_asset(terms["noise_sd"], asset)
    innovation_sd = _per_asset(terms["innovation_sd"], asset)
    if names:
        cell = _per_asset(terms["cell"], asset)
        n_cells = max(terms["cell"]) + 1
        noise_sd = _by_cell(noise_share, cell, n_cells).sqrt()
        innovation_sd = _by_cell(_innovation_sd, cell, n_cells)
    shocks = pl.sum_horizontal(
        news_shock * pl.col(_ETA_NEWS),
        value_shock * pl.col(_ETA_VALUE),
        pressure_sd * now("reversal") * pl.col(_XI),
        noise_sd * pl.col(_NOISE),
    )
    z = pl.sum_horizontal(
        kappa * pl.col(G_NEWS),
        value.rate * pl.col(G_VALUE),
        -reversal.sign * reversal.rate * pl.col(Q),
        pl.col(_SHOCKS),
    )
    drift = pl.lit(0.0)
    if momentum.strength != 0:
        drift = _loaded(mu, truth, terms["size"], config)
    target = (
        config.return_vol
        * pl.col(_VOL)
        * pl.sum_horizontal(
            math.sqrt(1 - config.factor_share)
            * _per_asset(truth.idio_vol, asset)
            * pl.col(Z),
            _loaded(factor, truth, terms["size"], config),
        )
    )
    industries = industry_names(config)
    industry = pl.lit(
        pl.Series([industries[j] for j in truth.industry], dtype=pl.Enum(industries))
    ).gather(pl.col(asset).to_physical())
    market_cap = _TYPICAL_CAP * _per_asset(truth.log_cap, asset).exp()
    features = _features(truth, config, terms, phases)
    full = (
        rows.lazy()
        .join(per_period.lazy(), on=ts, maintain_order="left")
        .with_columns((pl.col(ts) == pl.col(ts).first()).alias(_FIRST))
        .with_columns(
            _lagged(shock, start, asset, n).alias(_lag(shock))
            for shock, start in zip((_ETA_NEWS, _ETA_VALUE, _XI), starts)
        )
        .with_columns(
            g_news.cast(pl.Float32).alias(G_NEWS),
            g_value.cast(pl.Float32).alias(G_VALUE),
            q.cast(pl.Float32).alias(Q),
            shocks.alias(_SHOCKS),
        )
        .with_columns(z.alias(Z))
        .with_columns(
            drift.cast(pl.Float32).alias(DRIFT),
            target.alias(schema.target),
        )
        .with_columns(
            pl.col(ts).set_sorted(),
            industry.alias("industry"),
            market_cap.cast(pl.Float32).alias("market_cap"),
            pl.col(schema.target).shift(n).alias(schema.ret),
            (pl.col(_SHOCKS) / innovation_sd).alias(INNOVATION),
            pl.col(Z).cast(pl.Float32),
            *features,
        )
        .with_columns(
            (pl.col("volume") / pl.col("market_cap")).alias("turnover")
            if "turnover" in truth.columns
            else []
        )
        .select(
            ts,
            asset,
            *truth.columns,
            schema.ret,
            schema.target,
            INNOVATION,
            *STATES,
        )
        .collect()
    )
    return full, per_period.drop(_PERIOD)


# The oracle (`oracle_code`).

# Periods of the per-asset exponentially weighted variance of residual
# returns that standardises them for reversal's proxy: a quarter, long next
# to reversal's half-lives (at most 5), so the scale barely follows the
# flows it standardises.
REVERSAL_VOL_SPAN = 63

# Prefix of the oracle's scratch columns, dropped from its `features`.
_SCRATCH = "_s_"

# The oracle's prediction, a column of its `features`.
ORACLE_PREDICTION = "_oracle"
# The reference of a task's idea in `hidden_data`.
IDEA = "idea"

# The weights on the newest period the oracle's smoothing chooses from
# (`_twin_fit`); 1 is no smoothing.
ORACLE_SMOOTHING = (1.0, 0.5, 0.3, 0.2)


def oracle_column(name: str) -> str:
    """The oracle's column of mechanism `name`'s proxy (`oracle_code`)."""
    return f"_oracle_{name}"


def _strengths_at(truth: Truth, period: int) -> dict[str, float]:
    """Each active mechanism's path at `period`, apart from its drift: its
    life's multiplier, 0 once dead (`common.Life.multiplier`). Alpha code
    cannot read the drift, so the oracle takes its mean, 1."""
    return {
        name: m.life.multiplier(period) for name, m in truth.mechanisms.items() if m.on
    }


def twin(truth: Truth) -> Economic:
    """The oracle's twin market: the same market (`Truth`, report dates),
    other draws, from the twin stream, over the visible and hidden periods
    of `truth.config`, the one source of its shape.

    Every active mechanism's strength is held at its value at the end of
    the visible periods, period `truth.config.n_visible` (`_strengths_at`):
    the oracle knows the market as of then, not its path after. The
    oracle's weights and smoothing are chosen here, on data that is neither
    the visible nor the hidden panel.

    Args:
        truth: The market.

    Returns:
        The twin, its first hidden timestamp at `truth.config.n_visible`.
    """
    config = truth.config
    streams = _streams(truth.seed)
    draws, drift, starts = streams[5].spawn(3)
    rows, periods = _draws(
        draws,
        drift,
        config,
        0,
        config.n_visible + config.n_hidden,
        _noisy(tuple(truth.columns)),
    )
    full, factors = _build(
        rows,
        periods,
        _starts(starts, config),
        _report_phases(streams[4], config),
        config,
        truth,
        _strengths_at(truth, config.n_visible),
    )
    panel = _panel(full, config, truth)
    keys = (panel.schema.timestamp, panel.schema.asset)
    return Economic(
        seed=truth.seed,
        panel=panel,
        truth=truth,
        hidden_start=panel.timestamps[config.n_visible],
        innovation=full.select(*keys, INNOVATION),
        states=full.select(*keys, *STATES),
        factors=factors,
    )


# Code of one step of the oracle's `features`: column name to polars
# expression code, all computed together by one `with_columns`.
type Step = dict[str, str]


def _scratch(name: str) -> str:
    """The code of the oracle's scratch column `name`."""
    return f"pl.col({_SCRATCH + name!r})"


def _zscore_code(x: str, ts: str) -> str:
    """Code of `x` z-scored across assets per timestamp, missing at 0."""
    over = f".over({ts!r})"
    return f"(({x} - {x}.mean(){over}) / {x}.std(){over}).fill_nan(0.0).fill_null(0.0)"


def _weight(r: float) -> float:
    """The weight of a z-scored proxy of reliability r in their optimal
    combination: sqrt(r) / (1 - r)."""
    return math.sqrt(r) / (1 - r)


def _weighted_code(weights: dict[str, float]) -> str:
    """Code of the sum of expression codes, each times its weight."""
    terms = ", ".join(f"{w!r} * {code}" for code, w in weights.items())
    return f"pl.sum_horizontal({terms})"


def _news_steps(m: MechanismTruth, ts: str, asset: str) -> list[Step]:
    """News's proxy: its columns z-scored per timestamp and combined with
    their reliabilities' optimal weights. Event columns are forward-filled
    per asset from the last report, missing (before the first) at 0, and
    combined first into one stale proxy, as `column_attenuation` counts
    them."""
    rel = dict(zip(m.columns, m.reliabilities))
    events = [c for c in m.columns if CATALOGUE[c].form == "event"]
    filled = {
        _SCRATCH + c: f"pl.col({c!r}).forward_fill().over({asset!r})" for c in events
    }
    scored = {
        _SCRATCH + c: _zscore_code(_scratch(c) if c in events else f"pl.col({c!r})", ts)
        for c in m.columns
    }
    parts = {_scratch(c): _weight(rel[c]) for c in m.columns if c not in events}
    out = oracle_column(m.name)
    if not events:
        return [filled, scored, {out: _weighted_code(parts)}]
    combined = _SCRATCH + "events"
    s = sum(rel[c] / (1 - rel[c]) for c in events)
    parts[_scratch("events")] = _weight(s / (1 + s) * m.staleness**2)
    return [
        filled,
        scored,
        {combined: _weighted_code({_scratch(c): _weight(rel[c]) for c in events})},
        {combined: _zscore_code(_scratch("events"), ts)},
        {out: _weighted_code(parts)},
    ]


def _value_steps(m: MechanismTruth, ts: str) -> list[Step]:
    """Value's proxy: each level column's log, less its mean per timestamp
    over the industry, then over the size decile (the column's industry
    and size offsets), z-scored per timestamp; combined with their
    reliabilities' optimal weights."""
    decile = (
        f"((pl.col('market_cap').rank('ordinal') - 1) * 10 // pl.len()).over({ts!r})"
    )
    logs: Step = {_SCRATCH + c: f"pl.col({c!r}).log()" for c in m.columns}
    logs[_SCRATCH + "decile"] = decile
    return [
        logs,
        {
            _SCRATCH
            + c: f"{_scratch(c)} - {_scratch(c)}.mean().over({ts!r}, 'industry')"
            for c in m.columns
        },
        {
            _SCRATCH + c: f"{_scratch(c)} - {_scratch(c)}.mean().over({ts!r}, "
            f"{_SCRATCH + 'decile'!r})"
            for c in m.columns
        },
        {_SCRATCH + c: _zscore_code(_scratch(c), ts) for c in m.columns},
        {
            oracle_column(m.name): _weighted_code(
                {_scratch(c): _weight(r) for c, r in zip(m.columns, m.reliabilities)}
            )
        },
    ]


def _industry_return(ret: str, ts: str) -> Step:
    """The mean return of each row's industry at its timestamp, the first
    period's missing returns at 0."""
    return {
        _SCRATCH + "industry_ret": f"pl.col({ret!r}).fill_null(0.0).mean()"
        f".over({ts!r}, 'industry')"
    }


def _size_slope(ret: str, ts: str) -> list[Step]:
    """The steps shared by reversal and factor momentum: the industry's mean
    return (`_industry_return`), the standardised log market cap, then the
    per-timestamp slope of returns on it, the first period's missing
    returns at 0."""
    size = _scratch("size")
    return [
        _industry_return(ret, ts),
        {_SCRATCH + "size": _zscore_code("pl.col('market_cap').log()", ts)},
        {
            _SCRATCH + "slope": f"(pl.cov(pl.col({ret!r}).fill_null(0.0), {size})"
            f" / {size}.var()).over({ts!r}).fill_nan(0.0).fill_null(0.0)"
        },
    ]


def _reversal_steps(m: MechanismTruth, ts: str, asset: str, ret: str) -> list[Step]:
    """Reversal's proxy, the negated EMA with weight phi of the asset's past
    z (market rulings, amendment 2), z approximated by the return
    residualised per timestamp on industry and size (less its industry's
    mean return and the size slope times its standardised log market cap,
    `_size_slope`), over its per-asset EWM volatility of span
    `REVERSAL_VOL_SPAN`."""
    phi = 1.0 - m.rate
    resid = _scratch("resid")
    return [
        *_size_slope(ret, ts),
        {
            _SCRATCH + "resid": f"pl.col({ret!r}) - {_scratch('industry_ret')}"
            f" - {_scratch('slope')} * {_scratch('size')}"
        },
        {
            _SCRATCH + "resid_var": f"({resid} * {resid}).ewm_mean("
            f"span={REVERSAL_VOL_SPAN}, ignore_nulls=True).over({asset!r})"
        },
        {
            _SCRATCH + "z": f"({resid} / {_scratch('resid_var')}.sqrt())"
            ".fill_nan(0.0).fill_null(0.0)"
        },
        {
            oracle_column(m.name): f"-{_scratch('z')}.ewm_mean("
            f"alpha={1.0 - phi!r}, adjust=False).over({asset!r})"
        },
    ]


def _factor_steps(m: MechanismTruth, ts: str, asset: str, ret: str) -> list[Step]:
    """Factor momentum's proxy, sum_k b_ik m_k over the factors whose
    loadings are visible (market rulings, amendment 2): the trailing
    `FACTOR_WINDOW`-period mean of the asset's industry's mean return, plus
    the trailing mean of the per-timestamp slope of returns on the
    standardised log market cap times the asset's."""
    size = _scratch("size")
    trailing = f"rolling_mean({FACTOR_WINDOW}, min_samples=1).over({asset!r})"
    industry_ret, sizes, slope = _size_slope(ret, ts)
    return [
        industry_ret,
        sizes | {_SCRATCH + "industry_mom": f"{_scratch('industry_ret')}.{trailing}"},
        slope,
        {_SCRATCH + "size_mom": f"{_scratch('slope')}.{trailing}"},
        {
            oracle_column(m.name): f"{_scratch('industry_mom')}"
            f" + {_scratch('size_mom')} * {size}"
        },
    ]


def _proxy_steps(
    truth: Truth, schema: Schema, alive: Sequence[str], rank: bool = True
) -> list[Step]:
    """The oracle's `features`, as steps: each mechanism of `alive`'s proxy
    (`oracle_column`), every one causal (features at t, returns up to t),
    then, if `rank`, each as a unit-variance rank across assets per
    timestamp, missing at 0.

    Args:
        truth: The market.
        schema: The panel's column roles.
        alive: The mechanisms to proxy.
        rank: Whether to end with the ranks.

    Returns:
        The steps, in order; a step's columns may use the earlier steps'.
    """
    ts, asset, ret = schema.timestamp, schema.asset, schema.ret
    builders: dict[str, Callable[[MechanismTruth], list[Step]]] = {
        "news": lambda m: _news_steps(m, ts, asset),
        "value": lambda m: _value_steps(m, ts),
        "reversal": lambda m: _reversal_steps(m, ts, asset, ret),
        "factor_momentum": lambda m: _factor_steps(m, ts, asset, ret),
    }
    # Each mechanism's k-th step runs in the oracle's k-th: a column the
    # mechanisms share (the industry return) is the same code at the same
    # step.
    steps: list[Step] = []
    for name in alive:
        for k, step in enumerate(builders[name](truth.mechanisms[name])):
            if k == len(steps):
                steps.append({})
            steps[k] |= step
    if not rank:
        return steps
    ranks = {}
    for name in alive:
        x = f"pl.col({oracle_column(name)!r})"
        rank = f"(({x}.rank() - 0.5) / {x}.count() - 0.5) * 12**0.5"
        ranks[oracle_column(name)] = f"({rank}).over({ts!r}).fill_null(0.0)"
    return [*steps, ranks]


def proxy_code(truth: Truth, schema: Schema, names: Sequence[str]) -> str:
    """Alpha code whose `features` hold each of `names`' proxy, as the
    oracle builds it (`oracle_code`) but unranked, in `oracle_column`; its
    prediction is 0. For measuring a mechanism's column IC, on or off.

    Args:
        truth: The market.
        schema: The panel's column roles.
        names: Mechanisms; news and value need columns.

    Returns:
        The alpha code.

    Raises:
        ValueError: If news or value is named without columns.
    """
    bare = [
        k for k in names if k in ("news", "value") and not truth.mechanisms[k].columns
    ]
    if bare:
        raise ValueError(f"no columns observe {bare}")
    steps = _proxy_steps(truth, schema, names, rank=False)
    return _oracle_class(steps, {}, 1.0, schema.asset)


def _prediction_code(weights: dict[str, float], alpha: float, asset: str) -> str:
    """Code of the oracle's prediction: the proxies times their `weights`,
    summed, then, if `alpha` is below 1, its exponentially weighted mean
    per asset with weight `alpha` on the newest period."""
    # The 0 keeps an empty sum, every mechanism dead, valid.
    total = "pl.sum_horizontal(pl.lit(0.0)" + "".join(
        f", {w!r} * pl.col({n!r})" for n, w in weights.items()
    )
    total += ")"
    if alpha == 1.0:
        return total
    return f"{total}.ewm_mean(alpha={alpha!r}, adjust=False).over({asset!r})"


def _oracle_class(
    steps: list[Step], weights: dict[str, float], alpha: float, asset: str
) -> str:
    """The oracle's alpha code: `features` runs `steps`, adds the prediction
    (`_prediction_code`) as `ORACLE_PREDICTION` and drops the scratch
    columns; `predict` returns the prediction. The smoothing runs in
    `features`, on every period, since `predict` sees one block. `fit` does
    nothing: the weights and the smoothing are literals."""
    scratch = sorted({c for step in steps for c in step if c.startswith(_SCRATCH)})
    lines = [
        "class EconomicOracle(Alpha):",
        "    def features(self, df):",
        "        return (",
        "            df.lazy()",
    ]
    for step in [*steps, {ORACLE_PREDICTION: _prediction_code(weights, alpha, asset)}]:
        lines.append("            .with_columns(")
        lines += [
            f"                ({code}).alias({name!r})," for name, code in step.items()
        ]
        lines.append("            )")
    lines += [
        f"            .drop({scratch!r})",
        "            .collect()",
        "        )",
        "",
        "    def predict(self, df):",
        f"        return pl.col({ORACLE_PREDICTION!r})",
    ]
    return "\n".join(lines) + "\n"


def _twin_fit(
    truth: Truth,
    schema: Schema,
    steps: list[Step],
    alive: Sequence[str],
) -> tuple[dict[str, float], float]:
    """The oracle's weights and smoothing, chosen on the twin market
    (`twin`) once every proxy has its history: a report and a factor
    window.

    The weights maximise the ratio of the mean to the standard deviation of
    the combination's per-period IC: w = S^-1 mu, with mu and S the mean
    and covariance over periods of each proxy's per-period Pearson IC
    against the target (spec, "Baselines"; market rulings, amendment 6). A
    least-squares weighting maximises the pooled IC instead, and puts on
    factor momentum, whose IC swings with the factor returns, a weight
    in proportion to its mean IC. The least squares of a constant 1 on the
    per-period ICs, without intercept, is (S + mu mu')^-1 mu = S^-1 mu /
    (1 + mu' S^-1 mu): proportional, and the backtest's rank weights do
    not see the scale. polars has no linear solver; polars-ds's regression
    solves the small system.

    The smoothing is the weight alpha, of `ORACLE_SMOOTHING`, of the
    prediction's exponentially weighted mean per asset that gives the best
    net Sharpe on the twin (`metrics.performance` at the market's cost):
    smoothing trades a little IC for less turnover.

    Args:
        truth: The market.
        schema: The panel's column roles.
        steps: `_proxy_steps`.
        alive: The proxied mechanisms.

    Returns:
        Per proxy column (`oracle_column`), its weight; and alpha.

    Raises:
        ValueError: If the weights have no finite solution.
    """
    market = twin(truth)
    panel = market.panel
    config = truth.config
    ts, asset, target = schema.timestamp, schema.asset, schema.target
    model = compile_alpha(_oracle_class(steps, {}, 1.0, asset))()
    engineered = model.features(panel.observable).with_columns(
        panel.frame.get_column(target)
    )
    warm = pl.col(ts) >= panel.timestamps[max(FACTOR_WINDOW, config.report_every)]
    columns = [oracle_column(name) for name in alive]
    one = "_one"
    coefficients = (
        engineered.lazy()
        .filter(warm)
        .group_by(ts)
        .agg(pl.corr(c, target).alias(c) for c in columns)
        .fill_nan(0.0)
        .fill_null(0.0)
        .with_columns(pl.lit(1.0).alias(one))
        .select(pds.lin_reg(*columns, target=one, add_bias=False))
        .collect()
        .to_series()
        .explode()
    )
    if coefficients.len() != len(columns) or not coefficients.is_finite().all():
        raise ValueError(f"the oracle's weights have no solution: {coefficients}")
    weights = dict(zip(columns, coefficients.to_list()))
    # Each alpha's prediction from the oracle's own code: its class without
    # the proxy steps, whose columns `engineered` holds, runs the prediction
    # step alone.
    smoothed = engineered.with_columns(
        compile_alpha(_oracle_class([], weights, alpha, asset))()
        .features(engineered)
        .get_column(ORACLE_PREDICTION)
        .alias(f"_p{alpha}")
        for alpha in ORACLE_SMOOTHING
    ).filter(warm)
    sharpe = {
        alpha: metrics.performance(
            smoothed,
            f"_p{alpha}",
            target,
            ts,
            asset,
            config.cost,
            config.periods_per_year,
        ).sharpe
        for alpha in ORACLE_SMOOTHING
    }
    return weights, max(ORACLE_SMOOTHING, key=sharpe.__getitem__)


def oracle_code(truth: Truth, schema: Schema, n_visible: int) -> str:
    """The oracle's alpha: the best use of the columns given the true
    mechanisms, as of the end of the visible periods (spec, "Baselines").

    Each active mechanism still alive at period `n_visible`
    (`_strengths_at`) gets its proxy from its columns as the market
    rulings define them: news's and value's reliability-weighted columns,
    reversal's negated EMA of past residual returns, factor momentum's
    trailing factor returns on the visible loadings; each a unit-variance
    rank per timestamp (`_proxy_steps`). A dead mechanism is dropped. The
    proxies are summed with the weights that maximise the per-period IC's
    ratio of mean to standard deviation, and the sum is smoothed per asset
    with the exponentially weighted mean of best net Sharpe, both chosen on
    the twin market (`_twin_fit`) and held in the code as literals: `fit`
    does nothing. Everything is causal: the prediction at t uses features
    up to t.

    Args:
        truth: The market.
        schema: The panel's column roles.
        n_visible: Periods of the visible data: the market's own,
            `truth.config.n_visible`, which also sets the twin's shape.

    Returns:
        The alpha code.

    Raises:
        ValueError: If `n_visible` is not the market's.
    """
    if n_visible != truth.config.n_visible:
        raise ValueError(
            f"n_visible {n_visible} is not the market's {truth.config.n_visible}"
        )
    alive = [name for name, m in _strengths_at(truth, n_visible).items() if m > 0]
    steps = _proxy_steps(truth, schema, alive)
    weights, alpha = _twin_fit(truth, schema, steps, alive) if alive else ({}, 1.0)
    return _oracle_class(steps, weights, alpha, schema.asset)
