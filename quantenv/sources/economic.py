"""The economic market: returns built from price formation.

Four mechanisms move prices (spec, "The market"): news priced slowly
(`news`), a mispricing that closes slowly (`value`), flow pressure that
reverses (`reversal`) and factors whose expected returns persist
(`factor_momentum`). Two per-asset conditions, fixed over the panel, set
how strongly they act: attention (a level that speeds news pricing and
scales flows' variance) and crowding (an asset that is crowded prices news
twice as fast and has flows of 1.5 times the variance).

The agent sees the mechanisms through named columns drawn from `CATALOGUE`,
noisy proxies of the hidden states, so what it can reach is the column IC,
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

Caveat on column ICs: each mechanism's is computed as if it were the only
serially correlated part of z. Reversal's proxy, an EMA of past z, also
picks up the news and value gaps' momentum, so on a market with both its
measured IC differs from `reversal_column_ic`.
"""

import collections
import dataclasses
import datetime as dt
import math

import numpy as np

from quantenv.panel import Schema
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
    "beta_estimate": ColumnSpec(
        "none", "clutter", "Estimated market beta from past returns."
    ),
}


def _observing(observes: str) -> tuple[str, ...]:
    """The catalogue's drawable columns that observe `observes`, in order."""
    return tuple(
        name
        for name, spec in CATALOGUE.items()
        if spec.observes == observes and name not in FIXED
    )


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
            attention multiplier 1.
        value_half_life: Range of the value gap's half-life.
        reversal_half_life: Range of the flow pressure's half-life.
        factor_half_life: Range of the factor drifts' half-life.
        column_ic: Range each active mechanism's column IC is drawn from.
        active: Inclusive range of the number of active mechanisms.
        wrong_sign_prob: Chance that an active mechanism works the wrong
            way round (overreaction, momentum-like flow, reversing factors).
        news_share: Variance share of news shocks in z.
        value_share: Variance share of the value gap's shocks in z.
        factor_share: Variance share of factors in the total return.
        n_proxies: Inclusive range of the catalogue columns drawn for news
            and for value, capped at the catalogue's count.
        reliability: Range of each proxy column's reliability.
        n_clutter: Inclusive range of clutter columns, capped likewise.
        report_every: Periods between an asset's reports.
        life_mix: Each `common.LIFE_KINDS` kind of a mechanism's life with
            its probability.
        drift_sd: Standard deviation of a mechanism's relative strength
            drift; 0 for none.
        drift_persistence: AR(1) coefficient of the strength drift.
        decay_loss: Range of the share of its strength a decaying mechanism
            loses over the visible period.
        event_range: Range of a death or birth's period, as shares of the
            visible period.
        names: The market's drawn columns, without the fixed ones, in
            catalogue order (any other order is rejected); `task_config`
            sets them, so the schema is known before the seed. Empty:
            `ground_truth` draws them per seed, and `schema` lists the fixed
            columns only.
    """

    n_assets: int = 200
    n_visible: int = 2_000
    n_hidden: int = 5_000
    start: dt.datetime = dt.datetime(2005, 1, 3)
    bar: dt.timedelta | None = None
    cost: float = 2e-4
    style: str = "any"
    return_vol: float = 0.02
    tail_df: float = 4.0
    vol_persistence: float = 0.98
    vol_of_vol: float = 0.3
    idio_vol_spread: float = 0.4
    n_industries: int = 10
    attention_levels: tuple[float, ...] = (0.5, 1.0, 2.0)
    crowded_share: float = 1 / 3
    size_spread: float = 1.5
    news_half_life: tuple[float, float] = (10, 60)
    value_half_life: tuple[float, float] = (120, 750)
    reversal_half_life: tuple[float, float] = (1, 5)
    factor_half_life: tuple[float, float] = (60, 250)
    column_ic: tuple[float, float] = (0.006, 0.015)
    active: tuple[int, int] = (2, 4)
    wrong_sign_prob: float = 0.15
    news_share: float = 0.4
    value_share: float = 0.1
    factor_share: float = 0.3
    n_proxies: tuple[int, int] = (1, 3)
    reliability: tuple[float, float] = (0.3, 0.9)
    n_clutter: tuple[int, int] = (2, 6)
    report_every: int = 63
    life_mix: tuple[tuple[str, float], ...] = (
        ("steady", 0.3),
        ("decay", 0.4),
        ("death", 0.15),
        ("birth", 0.15),
    )
    drift_sd: float = 0.3
    drift_persistence: float = 0.995
    decay_loss: tuple[float, float] = (0.4, 0.6)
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
        order = [name for name in CATALOGUE if name not in FIXED]
        if not set(self.names) <= set(order) or list(self.names) != sorted(
            set(self.names), key=order.index
        ):
            raise ValueError(
                "names must be distinct catalogue columns in catalogue order,"
                f" got {self.names}"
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

    An inactive mechanism keeps its drawn half-life, rate and sign, with
    strength and ICs 0.

    Attributes:
        name: One of `MECHANISMS`.
        on: Whether it moves prices.
        sign: -1 if it works the wrong way round, else 1.
        half_life: Half-life of its state, in periods.
        rate: 1 - 0.5 ** (1 / half_life): the closing rate kappa of a gap
            (news: at attention multiplier 1, uncrowded), 1 - phi of the
            flow pressure, 1 - psi of the factor drifts.
        strength: News and value: the under-reaction u of the gap, which
            carries the sign (u < 0 when `sign` is -1). Reversal: the mean
            over assets of the flow pressure's shock variance sigma_xi^2;
            factor momentum: each factor drift's shock variance. Both are
            positive; their sign is only in `sign`.
        state_ic: IC of its hidden state's predictable part, implied by
            `column_ic` (magnitude).
        column_ic: IC its proxies reach, as drawn: its columns; for
            reversal the negated EMA of past z (`reversal_column_ic`); for
            factor momentum the trailing factor returns on the visible
            loadings (`visible_loading_share`) (magnitude).
        columns: Its catalogue columns in this market, in catalogue order.
        reliabilities: The reliability of each of `columns`.
        life: How its strength changes over time; None until drawn.
    """

    name: str
    on: bool
    sign: float
    half_life: float
    rate: float
    strength: float
    state_ic: float
    column_ic: float
    columns: tuple[str, ...]
    reliabilities: tuple[float, ...]
    life: Life | None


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
        columns: This market's columns, the fixed ones first, then the
            drawn ones in catalogue order.
        oracle_ic: IC of the best predictor built from the columns, against
            the total return.
    """

    mechanisms: dict[str, MechanismTruth]
    attention: tuple[int, ...]
    crowded: tuple[bool, ...]
    industry: tuple[int, ...]
    log_cap: tuple[float, ...]
    columns: dict[str, ColumnSpec]
    oracle_ic: float


def _streams(seed: int) -> list[np.random.SeedSequence]:
    """Independent streams, in order: metadata, visible periods, hidden
    periods, strength drift, events (the report schedule) and the oracle's
    twin market. Spawning more children keeps these unchanged."""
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
    and size (the standardised log market cap, variance 1).

    Args:
        industry: Per asset, its industry.
        n_industries: Number of industries.

    Returns:
        One variance per factor.
    """
    counts = collections.Counter(industry)
    shares = [counts[k] / len(industry) for k in range(n_industries)]
    return (_MARKET_LOADING_VAR, *(p * (1 - p) for p in shares), 1.0)


def visible_loading_share(loadings: tuple[float, ...]) -> float:
    """The share of tr(Sigma_mu Sigma_b) that factor momentum's proxy sees.

    The proxy is sum_k b_ik m_k over the factors whose loadings the agent
    sees, the industries and size; the market factor's loadings are hidden.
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
    leave of its variance 1.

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


def _used_shares(truth: Truth, config: Config) -> dict[Cell, dict[str, float]]:
    """Each mechanism's variance share in z, per cell.

    News, per asset: the predictable part kappa_i g plus the shock's part
    (a + kappa_i u) eta, a = 1 - u, Var eta = news_share; value likewise,
    with its own rate and share, and no attention. An inactive gap has
    u = 0: its shocks are priced at once and still take their share.
    Reversal: Var dq = 2 sigma_xi_i^2 / (1 + phi), with sigma_xi_i^2 the
    mean shock variance times the cell's `pressure_scale` over its mean.
    """
    levels = config.attention_levels
    weights = cells(truth.attention, truth.crowded)
    news, value, reversal = (truth.mechanisms[k] for k in MECHANISMS[:3])
    phi = 1.0 - reversal.rate
    mean_scale = sum(w * pressure_scale(c, levels) for c, w in weights.items())

    def gap(kappa: float, u: float, share: float) -> float:
        return (
            kappa**2 * ic.gap_variance(kappa, u, share)
            + (1 - u + kappa * u) ** 2 * share
        )

    out = {}
    for cell in weights:
        shock_var = reversal.strength * pressure_scale(cell, levels) / mean_scale
        out[cell] = {
            "news": gap(
                news_kappa(news.rate, cell, levels), news.strength, config.news_share
            ),
            "value": gap(value.rate, value.strength, config.value_share),
            "reversal": 2 * shock_var / (1 + phi),
        }
    return out


def reversal_column_ic(state_ic: float, phi: float, sign: float) -> float:
    """IC of the reversal proxy -sign * P_t, P_t = sum_{j>=0} phi^j z_{t-j},
    the EMA with weight phi of the asset's past z.

    The pressure's part of z_t is R_t = xi_t - s (1 - phi) q_{t-1}, s =
    sign (s = 1 gives dq_t), and the predictable part of z_{t+1} is
    p = -s (1 - phi) q_t. The rest of z is taken as serially uncorrelated
    (exact when reversal is the only mechanism with serial correlation in
    z; news and value add their own, see the module's caveat), so the
    proxy's IC is corr(P_t, q_t) times the state IC. With sigma^2 the shock
    variance, c = 1 + phi - s phi:

        Cov(R_{t-j}, q_t) = sigma^2 phi^j c / (1 + phi),
        so Cov(P_t, q_t) = sigma^2 c / ((1 + phi) (1 - phi^2));
        Cov(R_{t+h}, R_t) = sigma^2 phi^(h-1) (1 - phi) (phi / (1 + phi) - s)
            for h >= 1, Var z = 1,
        so (1 - phi^2) Var P_t = 1 + 2 sigma^2 phi (phi / (1 + phi) - s)
            / (1 + phi).

    Pooled over assets sigma^2 is its mean S, linear throughout. With
    S = y (1 + phi) / (1 - phi), y = state_ic^2 (`pressure_ic2` inverted):

        IC = y c / sqrt((1 - phi^2) (1 + k y)),
        k = 2 phi (phi - s (1 + phi)) / (1 - phi^2).

    At phi = 0 this is state_ic^2, the IC of -sign * r_t.

    Args:
        state_ic: The pressure's state IC.
        phi: The pressure's persistence.
        sign: The mechanism's sign.

    Returns:
        The proxy's IC.
    """
    y = state_ic**2
    c, k = _reversal_terms(phi, sign)
    return y * c / math.sqrt((1 - phi**2) * (1 + k * y))


def _reversal_terms(phi: float, sign: float) -> tuple[float, float]:
    """The c and k of `reversal_column_ic`."""
    c = 1.0 + phi - sign * phi
    k = 2 * phi * (phi - sign * (1 + phi)) / (1 - phi**2)
    return c, k


def _reversal_state_ic2(column_ic: float, phi: float, sign: float) -> float:
    """The squared state IC y whose reversal proxy reaches `column_ic`,
    inverting `reversal_column_ic`: the positive root of
    A y^2 - column_ic^2 k y - column_ic^2 = 0, A = c^2 / (1 - phi^2).

    Args:
        column_ic: The proxy's IC.
        phi: The pressure's persistence.
        sign: The mechanism's sign.

    Returns:
        y.
    """
    c, k = _reversal_terms(phi, sign)
    a = c**2 / (1 - phi**2)
    c2 = column_ic**2
    return (c2 * k + math.sqrt((c2 * k) ** 2 + 4 * a * c2)) / (2 * a)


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


def _draw_names(rng: np.random.Generator, config: Config) -> tuple[str, ...]:
    """Draws a market's columns: `n_proxies` of news's and of value's,
    every attention and crowding column, and `n_clutter` clutter columns.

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
    return tuple(name for name in CATALOGUE if name in chosen)


def _draw(u: float, bounds: tuple[float, float]) -> float:
    """The point a uniform draw `u` picks in `bounds`."""
    lo, hi = bounds
    return lo + u * (hi - lo)


def ground_truth(seed: int, config: Config) -> Truth:
    """Draws a market's mechanisms, universe and columns from the metadata
    stream, and solves each active mechanism's strength from its column IC.

    The draws, in order: the number of active mechanisms and which; per
    mechanism its column IC, half-life and sign; the columns (`_draw_names`,
    drawn even when `config.names` fixes them); news's and value's
    reliabilities, one per catalogue column; then per asset its industry,
    attention, crowding and log market cap.

    Args:
        seed: Non-negative integer seed.
        config: Generator parameters.

    Returns:
        The market's ground truth.

    Raises:
        ValueError: If a crowded, high-attention asset's news closing rate
            reaches 1, or the drawn ICs leave no room for noise in some
            asset's z or for unpredictable factor returns.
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

    industry = [0] * n
    for j, asset in enumerate(by_industry):
        industry[asset] = j % config.n_industries
    crowded = [False] * n
    for asset in by_crowding[: round(config.crowded_share * n)]:
        crowded[asset] = True
    universe = (attention, tuple(crowded), tuple(industry))

    mechanisms = {
        name: _mechanism(
            name, name in on, draws[name], names, reliability, universe, config
        )
        for name in MECHANISMS
    }
    columns = {name: CATALOGUE[name] for name in (*FIXED, *names)}
    idio = sum(mechanisms[k].column_ic ** 2 for k in MECHANISMS[:3])
    factor = mechanisms["factor_momentum"].column_ic ** 2
    truth = Truth(
        mechanisms=mechanisms,
        attention=attention,
        crowded=tuple(crowded),
        industry=tuple(industry),
        log_cap=log_cap,
        columns=columns,
        oracle_ic=math.sqrt((1 - config.factor_share) * idio + factor),
    )
    used = _used_shares(truth, config)
    worst = max(used.values(), key=lambda shares: sum(shares.values()))
    ic.check_room(max(worst, key=worst.__getitem__), sum(worst.values()))
    return truth


def _mechanism(
    name: str,
    on: bool,
    uniforms: list[float],
    names: tuple[str, ...],
    reliability: dict[str, dict[str, float]],
    universe: tuple[tuple[int, ...], tuple[bool, ...], tuple[int, ...]],
    config: Config,
) -> MechanismTruth:
    """One mechanism, its strength solved from its drawn column IC.

    News and value: the state IC is the column IC over the proxies'
    attenuation, `proxy_ic` of a state IC of 1. Reversal: the column IC is
    `reversal_column_ic`, inverted by `_reversal_state_ic2`. Factor
    momentum: `_factor_state_ic2` of the column IC over the square root of
    the visible loadings' share (`visible_loading_share`).

    Args:
        name: One of `MECHANISMS`.
        on: Whether it is active.
        uniforms: Uniform draws: its column IC, half-life and sign.
        names: The market's drawn columns.
        reliability: News's and value's reliability per catalogue column.
        universe: Per asset its attention level, crowding and industry.
        config: Generator parameters.

    Returns:
        The mechanism.

    Raises:
        ValueError: If a cell's news closing rate reaches 1, an active news
            or value mechanism has no columns, or factor momentum's drift
            takes all of the factors' share.
    """
    half_lives = {
        "news": config.news_half_life,
        "value": config.value_half_life,
        "reversal": config.reversal_half_life,
        "factor_momentum": config.factor_half_life,
    }
    half_life = _draw(uniforms[1], half_lives[name])
    rate = 1.0 - 0.5 ** (1.0 / half_life)
    sign = -1.0 if uniforms[2] < config.wrong_sign_prob else 1.0
    column_ic = _draw(uniforms[0], config.column_ic) if on else 0.0
    columns = tuple(c for c in _observing(name) if c in names)
    reliabilities = tuple(reliability[name][c] for c in columns)
    attention, crowded, industry = universe
    strength = state_ic = 0.0
    if on and name in ("news", "value"):
        if not columns:
            raise ValueError(f"{name}: active, but no column observes it")
        state_ic = column_ic / ic.proxy_ic(1.0, reliabilities)
    if name == "news":
        weights = cells(attention, crowded)
        kappas = tuple(news_kappa(rate, c, config.attention_levels) for c in weights)
        if max(kappas) >= 1:
            raise ValueError(
                f"news: closing rate {max(kappas):.3f} of a cell reaches 1"
            )
        per_u2 = ic.mixture_ic2(kappas, tuple(weights.values()), 1.0, config.news_share)
        strength = sign * state_ic / math.sqrt(per_u2)
    elif name == "value":
        strength = sign * ic.solve_underreaction(state_ic, rate, config.value_share)
    elif name == "reversal":
        phi = 1.0 - rate
        state_ic = math.sqrt(_reversal_state_ic2(column_ic, phi, sign))
        strength = state_ic**2 / ic.pressure_ic2(phi, 1.0, 1.0)
    elif on:
        psi = 1.0 - rate
        loadings = loading_variances(industry, config.n_industries)
        visible = visible_loading_share(loadings)
        drift_share = _factor_state_ic2(
            column_ic / math.sqrt(visible), psi, config.factor_share
        )
        # The factors' noise takes the rest of `factor_share`, equally
        # across factors like the drifts.
        ic.check_room(name, 1 - config.factor_share + drift_share)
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
        columns=columns,
        reliabilities=reliabilities,
        life=None,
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
