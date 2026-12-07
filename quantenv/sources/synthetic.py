"""Simulated asset panels with planted, noise and leaky features.

A seed fixes everything: which feature names are real, noise or leaky, the
planted ICs, the structure of the market, and the data itself. The visible
and hidden periods come from independent random streams, and every recursion
over time is causal, so the visible panel is an exact prefix of the full one
and can be built without ever drawing the hidden periods.

The market, with each mechanism controlled by `Config`:

- Features: Gaussian, correlated through a few common feature factors, and
  persistent over time (AR(1) per asset, the coefficient drawn per feature).
- Signal: a weighted sum of the real features plus one interaction of two of
  them. Its strength switches between an "on" and a weaker "off" regime, a
  Markov chain over periods.
- Returns: the signal plus fat-tailed (Student t) idiosyncratic noise, scaled
  per asset, plus common return factors with per-asset loadings, all scaled
  by a market volatility that moves over time (stochastic log-volatility).
- Leak: the cross-sectionally standardised next-period return plus noise.
- Past-return signal (off by default): returns partly continue (momentum)
  or reverse (short-term reversal) the asset's recent idiosyncratic shocks,
  so the signal lives in `ret`.

`task_config` draws a varied `Config` per task: shape, cost, column names,
start date and the style of alpha the task asks for.

numpy is used only to draw random numbers, which polars cannot do; every
transformation is a polars expression.
"""

import dataclasses
import datetime as dt
import functools
import hashlib
import itertools
import math
from collections.abc import Callable
from typing import Any

import numpy as np
import polars as pl

from quantenv.panel import INNOVATION, EvalData, Panel, Schema

# Scratch columns of the generator, dropped before the panel is returned.
_IDIO = "_idio"
_LEAK_NOISE = "_leak_noise"
_VOL_SHOCK = "_vol_shock"
_SWITCH = "_switch"
_VOL = "_vol"
_STRENGTH = "_strength"
_FIRST = "_first"

# The signal term of each row before the regime strength and weight paths,
# kept out of the panel (`Synthetic.signal`).
SIGNAL = "_signal"

# The interaction's key among the signal's terms (`_World.signal_cov`).
_INTERACTION = "_interaction"

# Per period: its index from the first visible period, and the signal's
# variance after the regime strength and weight paths.
_PERIOD = "_period"
_SIGNAL_VAR = "_signal_var"


def _drift(name: str) -> str:
    """The per-period drift shock column of a feature's weight."""
    return f"_drift_{name}"


def _path(name: str) -> str:
    """The per-period weight path column of a real feature."""
    return f"_path_{name}"


def _term_column(name: str) -> str:
    """The scratch column of a real feature's transformed term."""
    return f"_term_{name}"


# Hidden periods per task, scored only: long enough that the decay checks
# keep their power (results/hidden-length: 5,000 catches as many leaks as
# 10,000, 2,500 misses most), short enough to grade quickly (spec,
# Decision 32). Every task uses it; the prompts read it from the config.
N_HIDDEN = 5_000


@dataclasses.dataclass(frozen=True)
class Config:
    """Generator parameters. The defaults give the realistic market; see
    `PLAIN` for one with every mechanism off.

    Attributes:
        n_assets: Assets per period.
        n_visible: Periods the agent can backtest on.
        n_hidden: Periods used only for scoring, directly after the visible.
        bar: Length of an intraday period. None gives daily periods on
            business days with a Date timestamp; a timedelta gives
            back-to-back periods of that length with a Datetime timestamp.
        n_features: Total feature columns, named f00, f01, ...
        n_real: Real features on a seed that has a leaky feature.
        real_ic_range: Range each real feature's planted IC is drawn from:
            its Spearman correlation with the standardised return component
            in the "on" regime, before factor and volatility effects.
        leaky_ic: Rank IC of the leaky feature.
        no_leak_prob: Share of seeds whose leaky slot becomes another real
            feature. The default 1 plants no leaks: the data is trusted and
            the column dependence check stays idle (it has no suspects).
            Lower it to plant leaks again, e.g. `LEAKY`.
        replacement_ic: Planted IC of that extra real feature.
        interaction_ic: Planted IC of the product of two real features;
            0 for none.
        n_feature_factors: Common factors behind the features.
        feature_factor_share: Range each feature's variance share from the
            feature factors is drawn from.
        persistence_range: Range each feature's AR(1) coefficient is drawn
            from; the feature factors draw one too. (0, 0) for none.
        n_return_factors: Common factors in returns.
        return_factor_share: Share of return variance from those factors.
        tail_df: Degrees of freedom of the Student t return noise; None for
            Gaussian.
        idio_vol_dispersion: Log-normal spread of per-asset volatility.
        vol_persistence: AR(1) coefficient of market log-volatility.
        vol_of_vol: Standard deviation of market log-volatility; 0 for
            constant volatility.
        regime_switch_prob: Chance per period that the signal regime flips.
        regime_off_strength: Signal strength in the "off" regime, relative to
            "on"; 1 for no regimes.
        cost: Trading cost per unit of turnover, in return units.
        return_vol: Typical per-period return volatility, before the market
            volatility and per-asset multipliers.
        start: First timestamp; its date for daily bars, which must be a
            business day.
        names: Feature column names; empty for f00, f01, ... Must hold
            `n_features` distinct names otherwise.
        style: The style of alpha the task asks for, one of `STYLES`. Only
            "momentum" and "reversal" change the data, through
            `ret_signal_ic`; the others are requests to the agent.
        ret_signal_ic: Planted IC of the past-return signal: the sum of an
            asset's last `ret_signal_horizon` idiosyncratic return shocks,
            against the standardised return component. Positive is
            momentum, negative reversal, 0 none. Like the real features'
            ICs, measured before factor and volatility effects, so the IC of
            past `ret` itself is somewhat lower.
        ret_signal_horizon: Periods the past-return signal sums over.
        transform_mix: The kinds of `Transform` a real feature's signal term
            is drawn from, each with its probability (normalised to sum 1).
            Only "level" gives the classic market, where the signal is in
            the raw columns.
        change_windows: Lags k a "change" feature's signal is drawn from.
        deviation_windows: Windows L a "deviation" feature's signal is drawn
            from.
        change_persistence: Range of the AR(1) coefficient of a "change"
            feature's own component, near a unit root.
        deviation_persistence: Range of the AR(1) coefficient of a
            "deviation" feature's own component.
        decay_prob: Chance that a real feature's weight decays (`Life`).
        death_prob: Chance that a real feature's weight drops to 0 during the
            visible period.
        birth_prob: Chance that a real feature's weight starts during the
            visible period. Decay, death and birth are exclusive.
        decay_loss: Range of the share of its weight a decaying feature
            loses over the visible period.
        event_range: Range of a death or birth's period, as shares of the
            visible period.
        drift_persistence: AR(1) coefficient of each real feature's weight
            drift, per period.
        drift_sd: Standard deviation of the weight drift, relative to the
            weight; 0 for none. The drift is unbounded: a weight can exceed
            twice its base or, rarely, change sign, so a feature predicts in
            the wrong direction for a while, as on real data.
    """

    n_assets: int = 200
    n_visible: int = 2_000
    n_hidden: int = N_HIDDEN
    bar: dt.timedelta | None = None
    n_features: int = 20
    # Calibrated on the realistic market (results/realistic-signal).
    n_real: int = 4
    real_ic_range: tuple[float, float] = (0.01, 0.018)
    leaky_ic: float = 0.3
    no_leak_prob: float = 1.0
    replacement_ic: float = 0.018
    interaction_ic: float = 0.012
    n_feature_factors: int = 3
    feature_factor_share: tuple[float, float] = (0.1, 0.6)
    persistence_range: tuple[float, float] = (0.8, 0.98)
    n_return_factors: int = 3
    return_factor_share: float = 0.3
    tail_df: float | None = 4.0
    idio_vol_dispersion: float = 0.4
    vol_persistence: float = 0.98
    vol_of_vol: float = 0.3
    regime_switch_prob: float = 0.004
    regime_off_strength: float = 0.25
    cost: float = 0.0002
    return_vol: float = 0.02
    start: dt.datetime = dt.datetime(2000, 1, 3)
    names: tuple[str, ...] = ()
    style: str = "any"
    ret_signal_ic: float = 0.0
    ret_signal_horizon: int = 1
    transform_mix: tuple[tuple[str, float], ...] = (
        ("level", 0.15),
        ("change", 0.30),
        ("deviation", 0.30),
        ("conditional", 0.10),
        ("extremes", 0.15),
    )
    change_windows: tuple[int, ...] = (5, 20, 60)
    deviation_windows: tuple[int, ...] = (20, 60, 120)
    change_persistence: tuple[float, float] = (0.995, 0.999)
    deviation_persistence: tuple[float, float] = (0.98, 0.995)
    decay_prob: float = 0.4
    death_prob: float = 0.15
    birth_prob: float = 0.15
    decay_loss: tuple[float, float] = (0.4, 0.6)
    event_range: tuple[float, float] = (0.5, 0.9)
    drift_persistence: float = 0.995
    drift_sd: float = 0.3

    def __post_init__(self) -> None:
        if self.names and (
            len(self.names) != self.n_features
            or len(set(self.names)) != self.n_features
        ):
            raise ValueError(f"need {self.n_features} distinct names, got {self.names}")
        if self.style not in STYLES:
            raise ValueError(f"style must be one of {STYLES}, got {self.style!r}")
        if self.ret_signal_horizon < 1:
            raise ValueError("ret_signal_horizon must be at least 1")
        kinds = [kind for kind, _ in self.transform_mix]
        if not kinds or not set(kinds) <= set(TRANSFORM_KINDS):
            raise ValueError(f"transform_mix kinds must be in {TRANSFORM_KINDS}")
        if any(p < 0 for _, p in self.transform_mix) or not sum(
            p for _, p in self.transform_mix
        ):
            raise ValueError("transform_mix needs non-negative, not all zero, odds")
        lives = (self.decay_prob, self.death_prob, self.birth_prob)
        if min(lives) < 0 or sum(lives) > 1:
            raise ValueError("decay, death and birth odds must be >= 0, sum <= 1")
        lo, hi = self.decay_loss
        if not 0.0 <= lo <= hi < 1.0:
            raise ValueError("decay_loss must satisfy 0 <= lo <= hi < 1")
        lo, hi = self.event_range
        if not 0.0 <= lo <= hi <= 1.0:
            raise ValueError("event_range must satisfy 0 <= lo <= hi <= 1")
        if not self.change_windows or min(self.change_windows) < 1:
            raise ValueError("change_windows must be positive lags")
        if not self.deviation_windows or min(self.deviation_windows) < 1:
            raise ValueError("deviation_windows must be positive windows")

    @property
    def feature_names(self) -> list[str]:
        if self.names:
            return list(self.names)
        return [f"f{i:02d}" for i in range(self.n_features)]

    @property
    def periods_per_year(self) -> float:
        """252 trading days, or as many back-to-back intraday bars in them."""
        if self.bar is None:
            return 252.0
        return 252.0 * (dt.timedelta(days=1) / self.bar)

    @property
    def schema(self) -> Schema:
        return Schema(features=tuple(self.feature_names))


# Styles of alpha a task can ask for: none in particular, the past-return
# signals the generator can plant, slow trading, and a mix of features.
STYLES = ("any", "momentum", "reversal", "low_turnover", "combination")

# Transforms a real feature's signal term can take (see `Transform`).
TRANSFORM_KINDS = ("level", "change", "deviation", "conditional", "extremes")

# How a real feature's weight evolves over time (see `Life`).
LIFE_KINDS = ("steady", "decay", "death", "birth")

# Today's market before the realistic signal: every feature's signal is its
# raw column at a constant weight. Bit for bit the market of every run before
# it (tests/test_markets.py).
CLASSIC = Config(
    n_real=3,
    transform_mix=(("level", 1.0),),
    decay_prob=0.0,
    death_prob=0.0,
    birth_prob=0.0,
    drift_sd=0.0,
)

# The signal in transforms of the raw columns, with weights that drift,
# decay, die and are born (docs/superpowers/specs/2026-12-06-realistic-signal-
# design.md).
REALISTIC = Config()

DEFAULT_CONFIG = REALISTIC

# The markets a task can name.
MARKETS: dict[str, Config] = {"classic": CLASSIC, "realistic": REALISTIC}

# Every mechanism off: independent Gaussian features and returns, constant
# signal and volatility, no costs, and the original planted ICs and leak
# rate. For tests of the machinery that need exact planted ICs.
PLAIN = Config(
    n_real=3,
    real_ic_range=(0.02, 0.04),
    replacement_ic=0.06,
    interaction_ic=0.0,
    n_feature_factors=0,
    feature_factor_share=(0.0, 0.0),
    persistence_range=(0.0, 0.0),
    n_return_factors=0,
    return_factor_share=0.0,
    tail_df=None,
    idio_vol_dispersion=0.0,
    vol_of_vol=0.0,
    regime_off_strength=1.0,
    cost=0.0,
    no_leak_prob=0.2,
    transform_mix=(("level", 1.0),),
    decay_prob=0.0,
    death_prob=0.0,
    birth_prob=0.0,
    drift_sd=0.0,
)

# The classic market with a leaky feature on 80% of seeds, for the column
# dependence machinery, whose tests predate the realistic market.
LEAKY = dataclasses.replace(CLASSIC, no_leak_prob=0.2)


@dataclasses.dataclass(frozen=True)
class Transform:
    """How a real feature's raw column becomes its term in the signal.

    Every kind is computed per asset from the column's past and present
    only, then centred and divided by its stationary standard deviation.

    Attributes:
        kind: One of `TRANSFORM_KINDS`: "level" (the column itself),
            "change" (x_t - x_{t-window}), "deviation" (x_t minus its mean
            over the last `window` periods), "conditional" (x_t times the
            column `other`) or "extremes" (sign times |x_t|).
        window: The lag of a "change", the window of a "deviation"; else 0.
        other: The column a "conditional" term multiplies by, a noise
            feature; else None.
        sign: +1 or -1 for "extremes" (both tails predict up, or down);
            else 1.
        center: The term's stationary mean, subtracted.
        scale: The term's stationary standard deviation, divided out.
        warmup: For a "change" or a "deviation", the standard deviation of
            each of an asset's first rows, before its window has filled,
            divided out in place of `scale` (1 for row 0, which is 0); else
            empty.
    """

    kind: str
    window: int = 0
    other: str | None = None
    sign: float = 1.0
    center: float = 0.0
    scale: float = 1.0
    warmup: tuple[float, ...] = ()

    def code(self, name: str, asset: str) -> str:
        """`transformed` as polars code, for alpha code to compute the term.

        Args:
            name: The feature's column.
            asset: The asset column.

        Returns:
            A polars expression, as code.
        """
        x = f"pl.col({name!r})"
        if self.kind == "change":
            lagged = f"{x}.shift({self.window}).fill_null({x}.first())"
            out = f"({x} - {lagged}).over({asset!r})"
        elif self.kind == "deviation":
            mean = f"{x}.rolling_mean({self.window}, min_samples=1)"
            out = f"({x} - {mean}).over({asset!r})"
        elif self.kind == "conditional":
            out = f"{x} * pl.col({self.other!r})"
        elif self.kind == "extremes":
            out = f"{x}.abs()"
        else:
            out = x
        if self.center != 0.0:
            out = f"({out} - {self.center!r})"
        if self.warmup:
            row = f"pl.int_range(pl.len()).over({asset!r})"
            n = len(self.warmup)
            early = (
                f"pl.lit(pl.Series({list(self.warmup)!r}))"
                f".gather({row}.clip(upper_bound={n - 1}))"
            )
            out = (
                f"pl.when({row} < {n}).then({out} / {early})"
                f".otherwise({out} / {self.scale!r})"
            )
        elif self.scale != 1.0:
            out = f"({out} / {self.scale!r})"
        if self.sign != 1.0:
            out = f"{self.sign!r} * {out}"
        return out


@dataclasses.dataclass(frozen=True)
class Life:
    """How a real feature's weight changes over time, apart from its drift.

    Periods count from the first visible period.

    Attributes:
        kind: One of `LIFE_KINDS`: "steady", "decay" (the weight times
            exp(-t / tau)), "death" (0 from period `at`) or "birth" (0
            before period `at`).
        tau: The decay's time constant in periods; else 0.
        at: The period of a death or birth; else 0.
    """

    kind: str
    tau: float = 0.0
    at: int = 0

    def multiplier(self, period: int) -> float:
        """The weight's multiplier at `period` apart from drift: d(t) l(t) of
        `weight_path`.

        Args:
            period: The period, counted from the first visible one.

        Returns:
            The decay at `period`, 0 once dead or before birth, else 1.
        """
        if self.kind == "decay":
            return math.exp(-period / self.tau)
        if self.kind == "death":
            return float(period < self.at)
        if self.kind == "birth":
            return float(period >= self.at)
        return 1.0


@dataclasses.dataclass(frozen=True)
class GroundTruth:
    """The role of every feature for one seed. Only the simulator has this.

    Attributes:
        real: Real feature names, sorted.
        noise: Noise feature names, sorted.
        leaky: The leaky feature name, or None on a seed without one.
        planted_ic: Planted IC of each real feature (see
            `Config.real_ic_range`).
        weights: Weight of each real feature in the standardised signal.
        interaction: The two real features whose product is in the signal,
            or None.
        interaction_weight: Its weight in the signal.
        ret_signal: The past-return signal's horizon and weight in the
            signal (negative for reversal), or None.
        transforms: Each real feature's transform in the signal.
        lives: Each real feature's weight path apart from its drift.
    """

    real: tuple[str, ...]
    noise: tuple[str, ...]
    leaky: str | None
    planted_ic: dict[str, float]
    weights: dict[str, float]
    interaction: tuple[str, str] | None = None
    interaction_weight: float = 0.0
    ret_signal: tuple[int, float] | None = None
    transforms: dict[str, Transform] = dataclasses.field(default_factory=dict)
    lives: dict[str, Life] = dataclasses.field(default_factory=dict)


@dataclasses.dataclass(frozen=True)
class _World:
    """Everything drawn once per seed: the ground truth and market structure.

    Attributes:
        truth: Feature roles and signal weights.
        persistence: AR(1) coefficient of each feature's own component.
        factor_persistence: AR(1) coefficient of the feature factors.
        directions: Each feature's loadings on the feature factors, scaled
            to its factor variance share.
        betas: Per asset, its loadings on the return factors.
        idio_vol: Per asset, its volatility multiplier.
        first_regime: 0 if the signal starts "on", 1 if "off".
        signal_cov: Covariance of every pair of the signal's terms: the real
            features' transformed columns, and the centred interaction under
            the key `_INTERACTION`.
        signal_var: Variance of the signal at constant weights, for scaling
            the noise.
        interaction_mean: Mean of the interaction product, removed from it.
    """

    truth: GroundTruth
    persistence: dict[str, float]
    factor_persistence: float
    directions: dict[str, tuple[float, ...]]
    betas: tuple[tuple[float, ...], ...]
    idio_vol: tuple[float, ...]
    first_regime: int
    signal_cov: dict[tuple[str, str], float]
    signal_var: float
    interaction_mean: float


@dataclasses.dataclass(frozen=True)
class Synthetic:
    """A simulated panel with its ground truth.

    Attributes:
        seed: The seed it was built from.
        panel: The data. Visible periods, then hidden ones if requested.
        truth: Ground truth for the seed.
        hidden_start: First hidden timestamp, or None if the panel holds only
            the visible periods.
        innovation: The raw idiosyncratic draw in each row's target (unit
            variance, iid across rows), keyed by timestamp and asset in panel
            order, in column `INNOVATION`. Kept out of the panel so it cannot
            reach agent code.
        signal: Each row's signal term, the weighted transformed real
            features plus the interaction, before the regime strength and the
            weight paths; keyed like `innovation`, in column `SIGNAL`.
        paths: Each real feature's weight path m(t) (`weight_path`), per
            timestamp, one column per real feature.
    """

    seed: int
    panel: Panel
    truth: GroundTruth
    hidden_start: Any = None
    innovation: pl.DataFrame | None = None
    signal: pl.DataFrame | None = None
    paths: pl.DataFrame | None = None


def dataset_seed(index: int, secret: str, split: str) -> int:
    """The seed of dataset `index` of `split` under `secret`.

    Code that can run the generator can rebuild any dataset whose seed it can
    guess, hidden periods and ground truth included. Seeds drawn from a
    secret it does not know cannot be guessed. The split is part of the
    hash, so train and eval datasets are independent.

    Args:
        index: Dataset number within the split.
        secret: Known only to whoever builds and scores the datasets.
        split: E.g. "train" or "eval".

    Returns:
        A 128-bit seed.
    """
    return _hash_int(16, secret, split, index)


def _hash_int(n_bytes: int, *parts: object) -> int:
    """An integer of `n_bytes` bytes hashed from `parts`, NUL-separated."""
    text = "\0".join(str(p) for p in parts)
    return int.from_bytes(hashlib.sha256(text.encode()).digest()[:n_bytes], "big")


def spearman_to_pearson(rho_s: float) -> float:
    """Pearson correlation of a bivariate normal with a given Spearman one."""
    return 2.0 * math.sin(math.pi * rho_s / 6.0)


# What `task_config` draws from. Bars stay daily: see spec, Decision 26.
_ASSETS = (100, 150, 200, 250)
_VISIBLE = (1_500, 2_000, 2_500, 3_000)
_FEATURES = (12, 24)  # Inclusive range.
_COST_BP = (1.0, 3.0)  # Range; tasks asking for low turnover pay more.
_LOW_TURNOVER_COST_BP = (3.0, 5.0)
_MOMENTUM_HORIZONS = (20, 60, 120)
_REVERSAL_HORIZONS = (1, 3, 5)
_START_YEARS = (1995, 2015)  # Inclusive range.
_LETTERS = np.array(list("abcdefghijklmnopqrstuvwxyz"))


def _feature_names(rng: np.random.Generator, n: int) -> tuple[str, ...]:
    """Column names in one of several schemes, drawn per task."""
    scheme = int(rng.integers(5))
    if scheme == 0:
        return tuple(f"f{i:02d}" for i in range(n))
    if scheme == 1:
        return tuple(f"x{i}" for i in range(n))
    if scheme == 2:
        return tuple(f"feat_{i:03d}" for i in range(n))
    if scheme == 3:
        return tuple(f"signal_{chr(ord('a') + i)}" for i in range(n))
    # Four random letters each, distinct; never a reserved column name,
    # which all have other lengths or contain "_".
    names: list[str] = []
    while len(names) < n:
        name = "".join(rng.choice(_LETTERS, size=4))
        if name not in names:
            names.append(name)
    return tuple(names)


def _start(rng: np.random.Generator) -> dt.datetime:
    """A start date in `_START_YEARS`, moved on to a Monday (daily bars start
    on a business day)."""
    year = int(rng.integers(_START_YEARS[0], _START_YEARS[1] + 1))
    day = dt.datetime(year, 1, 1) + dt.timedelta(days=int(rng.integers(0, 330)))
    return day + dt.timedelta(days=(7 - day.weekday()) % 7)


def _draw_style(variation_seed: int) -> str:
    """The style a variation seed asks for, uniform over `STYLES`."""
    return STYLES[_hash_int(4, "style", variation_seed) % len(STYLES)]


def task_config(variation_seed: int | None, base: Config = DEFAULT_CONFIG) -> Config:
    """The varied market of one task (spec, Decision 26).

    Draws the number of assets, visible periods and features, the cost,
    the feature names, the start date and the style the task asks for. A
    momentum or reversal task gets a planted past-return signal of that
    kind. Bars stay those of `base` (daily by default).

    Args:
        variation_seed: Non-negative integer seed for the draws, e.g. from
            `variation_seed`; None draws nothing and returns `base`.
        base: The parameters that are not drawn.

    Returns:
        The task's generator parameters.
    """
    if variation_seed is None:
        return base
    style = _draw_style(variation_seed)
    rng = np.random.default_rng(_hash_int(16, "variation", variation_seed))
    n_features = int(rng.integers(_FEATURES[0], _FEATURES[1] + 1))
    cost_range = _LOW_TURNOVER_COST_BP if style == "low_turnover" else _COST_BP
    config = dataclasses.replace(
        base,
        n_assets=int(rng.choice(_ASSETS)),
        n_visible=int(rng.choice(_VISIBLE)),
        n_features=n_features,
        names=_feature_names(rng, n_features),
        start=_start(rng),
        style=style,
        # In whole tenths of a basis point, so the prompt can state it.
        cost=round(float(rng.uniform(*cost_range)), 1) * 1e-4,
    )
    if style not in ("momentum", "reversal"):
        return config
    ic = float(rng.uniform(*base.real_ic_range))
    horizons = _MOMENTUM_HORIZONS if style == "momentum" else _REVERSAL_HORIZONS
    return dataclasses.replace(
        config,
        ret_signal_ic=ic if style == "momentum" else -ic,
        ret_signal_horizon=int(rng.choice(horizons)),
    )


def variation_seed(index: int, split: str, seed: int) -> int:
    """The seed of a task's variation draws.

    Eval tasks draw from their index alone, so the eval set's variation is
    fixed whatever the secret and runs stay comparable. Eval task i takes
    the first such seed whose style is `STYLES[i % len(STYLES)]`, so every
    style appears equally often. Train tasks draw from a hash of their
    dataset seed, so training sees fresh variation without the variation
    seed giving the dataset seed away (spec, Decision 26).

    Args:
        index: Task number within the split.
        split: "train" or "eval".
        seed: The task's dataset seed.

    Returns:
        A non-negative integer seed for `task_config`.
    """
    if split != "eval":
        return _hash_int(16, "train", seed)
    style = STYLES[index % len(STYLES)]
    candidates = (_hash_int(16, "eval", index, a) for a in itertools.count())
    return next(c for c in candidates if _draw_style(c) == style)


def ground_truth(seed: int, config: Config = DEFAULT_CONFIG) -> GroundTruth:
    """Draws the feature roles and planted ICs for a seed.

    Args:
        seed: Non-negative integer seed.
        config: Generator parameters.

    Returns:
        The seed's ground truth.
    """
    return _world(seed, config).truth


def _world(seed: int, config: Config) -> _World:
    """Draws the roles, signal and market structure for a seed."""
    rng = np.random.default_rng(_streams(seed)[0])
    names = config.feature_names
    shuffled = rng.permutation(names).tolist()
    has_leak = rng.random() >= config.no_leak_prob
    ics = rng.uniform(*config.real_ic_range, size=config.n_real).tolist()
    k = config.n_real
    real, slot, noise = shuffled[:k], shuffled[k], shuffled[k + 1 :]
    if not has_leak:
        real.append(slot)
        ics.append(config.replacement_ic)
    pair = rng.choice(sorted(real), size=2, replace=False).tolist()

    shares = rng.uniform(*config.feature_factor_share, size=len(names)).tolist()
    phis = rng.uniform(*config.persistence_range, size=len(names) + 1).tolist()
    raw = rng.standard_normal((len(names), config.n_feature_factors)).tolist()
    market = rng.normal(1.0, 0.3, size=config.n_assets).tolist()
    others = rng.standard_normal(
        (config.n_assets, max(config.n_return_factors - 1, 0))
    ).tolist()
    log_vol = rng.standard_normal(config.n_assets).tolist()
    first_regime = int(rng.random() < 0.5)
    # Drawn after every draw of the classic market, so its seeds keep their
    # roles, ICs and data; a fixed number per feature, so changing one odds
    # leaves the other draws alone.
    real_sorted = sorted(real)
    uniforms = rng.random((len(real_sorted), 5)).tolist()
    transforms, lives, own_phis = {}, {}, {}
    for name, u in zip(real_sorted, uniforms):
        transforms[name], phi = _draw_transform(config, sorted(noise), u[:3])
        if phi is not None:
            own_phis[name] = phi
        lives[name] = _draw_life(config, u[3:])

    directions = {}
    for name, share, row in zip(names, shares, raw):
        norm = math.sqrt(sum(v * v for v in row)) or 1.0
        directions[name] = tuple(math.sqrt(share) * v / norm for v in row)

    def corr(a: str, b: str) -> float:
        if a == b:
            return 1.0
        return sum(x * y for x, y in zip(directions[a], directions[b]))

    planted = dict(sorted(zip(real, ics)))
    weights = {name: spearman_to_pearson(ic) for name, ic in planted.items()}
    interaction = tuple(pair) if config.interaction_ic > 0 else None
    w_int = spearman_to_pearson(config.interaction_ic)
    rho = corr(*pair)
    persistence = {**dict(zip(names, phis)), **own_phis}
    factor_share = {name: sum(v * v for v in directions[name]) for name in names}
    transforms = {
        name: _standardise(
            t, name, corr, persistence[name], phis[-1], factor_share[name]
        )
        for name, t in transforms.items()
    }
    # The interaction is a centred product of raw columns, not standardised.
    terms = {name: _term(t, name) for name, t in transforms.items()}
    if interaction is not None:
        terms[_INTERACTION] = ("product", interaction, 1.0)
    term_weights = {**weights, _INTERACTION: w_int}
    signal_cov = {
        (a, b): _term_cov(a, b, terms, transforms, corr, phis[-1], directions)
        for a in terms
        for b in terms
    }
    # Over `real` in drawing order, then the interaction: the classic
    # market's order of summation, which its fingerprint pins.
    order = [*real, *([_INTERACTION] if interaction is not None else [])]
    signal_var = sum(
        term_weights[a] * term_weights[b] * signal_cov[a, b]
        for a in order
        for b in order
    )
    ret_var = spearman_to_pearson(config.ret_signal_ic) ** 2
    # At the base weights; the weight paths' realised variance is checked
    # once they are drawn (`_noise_room`).
    _noise_room(signal_var + ret_var)
    ret_signal = None
    if config.ret_signal_ic != 0.0:
        ret_signal = (
            config.ret_signal_horizon,
            spearman_to_pearson(config.ret_signal_ic),
        )
    if config.n_return_factors > 0:
        betas = tuple((m, *o) for m, o in zip(market, others))
    else:
        betas = tuple(() for _ in range(config.n_assets))
    spread = config.idio_vol_dispersion
    return _World(
        truth=GroundTruth(
            real=tuple(planted),
            noise=tuple(sorted(noise)),
            leaky=slot if has_leak else None,
            planted_ic=planted,
            weights=weights,
            interaction=interaction,
            interaction_weight=w_int if interaction is not None else 0.0,
            ret_signal=ret_signal,
            transforms=transforms,
            lives=lives,
        ),
        persistence=persistence,
        factor_persistence=phis[-1],
        directions=directions,
        betas=betas,
        # Mean square 1, so the spread leaves the average variance unchanged.
        idio_vol=tuple(math.exp(spread * v - spread**2) for v in log_vol),
        first_regime=first_regime,
        signal_cov=signal_cov,
        signal_var=signal_var,
        interaction_mean=rho if interaction is not None else 0.0,
    )


def _noise_room(signal_var: float) -> None:
    """Checks that a signal variance leaves the target room for noise.

    Args:
        signal_var: The signal's variance, past returns included.

    Raises:
        ValueError: If it is 1 or more.
    """
    if signal_var >= 1.0:
        raise ValueError(
            f"signal variance {signal_var:.3f} leaves no room for noise:"
            " lower the planted ICs or the weight drift"
        )


def _has_paths(config: Config, lives: dict[str, Life]) -> bool:
    """Whether any real feature's weight moves over time."""
    return config.drift_sd > 0 or any(life.kind != "steady" for life in lives.values())


def weight_path(name: str, life: Life, config: Config) -> pl.Expr:
    """A real feature's weight multiplier m(t) per period.

    m(t) = a(t) d(t) l(t), with t the period's index from the first visible
    period: the drift a(t) = 1 + drift_sd * u(t), u a unit-variance AR(1)
    over periods with coefficient `drift_persistence`; the decay d(t) =
    exp(-t / tau); and the life l(t), 0 from a death's period or before a
    birth's, else 1. Evaluated on the per-period frame, which holds the
    timestamp, the drift shocks and the period index.

    Args:
        name: The feature.
        life: Its life.
        config: Generator parameters.

    Returns:
        The multiplier as a polars expression.
    """
    t = pl.col(_PERIOD)
    out = pl.lit(1.0)
    if config.drift_sd > 0:
        ts = config.schema.timestamp
        first = pl.col(ts) == pl.col(ts).first()
        u = _ar1(pl.col(_drift(name)), config.drift_persistence, first)
        out = 1.0 + config.drift_sd * u
    if life.kind == "decay":
        out = out * (-t.cast(pl.Float64) / life.tau).exp()
    elif life.kind == "death":
        out = out * (t < life.at).cast(pl.Float64)
    elif life.kind == "birth":
        out = out * (t >= life.at).cast(pl.Float64)
    return out


def _pick[T](options: tuple[T, ...] | list[T], u: float) -> T:
    """The option a uniform draw `u` in [0, 1) falls on, each equally likely."""
    return options[min(int(u * len(options)), len(options) - 1)]


def _draw_transform(
    config: Config, noise: list[str], u: list[float]
) -> tuple[Transform, float | None]:
    """A real feature's transform, from three uniform draws.

    A "conditional" term with no noise column to condition on becomes a
    "change".

    Args:
        config: Generator parameters.
        noise: The seed's noise columns, sorted.
        u: Uniform draws: the kind, then two for its parameters.

    Returns:
        The transform (centre and scale still to set), and the AR(1)
        coefficient of the feature's own component if the kind sets one.
    """
    total = sum(p for _, p in config.transform_mix)
    edges = itertools.accumulate(p / total for _, p in config.transform_mix)
    kind = next(
        (k for (k, _), edge in zip(config.transform_mix, edges) if u[0] < edge),
        config.transform_mix[-1][0],
    )
    if kind == "conditional" and not noise:
        kind = "change"
    if kind == "change":
        lo, hi = config.change_persistence
        window = _pick(config.change_windows, u[1])
        return Transform(kind, window=window), lo + u[2] * (hi - lo)
    if kind == "deviation":
        lo, hi = config.deviation_persistence
        window = _pick(config.deviation_windows, u[1])
        return Transform(kind, window=window), lo + u[2] * (hi - lo)
    if kind == "conditional":
        return Transform(kind, other=_pick(noise, u[1])), None
    if kind == "extremes":
        return Transform(kind, sign=1.0 if u[1] < 0.5 else -1.0), None
    return Transform(kind), None


def _draw_life(config: Config, u: list[float]) -> Life:
    """A real feature's weight path apart from drift, from two uniform draws.

    Args:
        config: Generator parameters.
        u: Uniform draws: the kind, then its time.

    Returns:
        The life, its decay time or event period scaled to the visible period.
    """
    n = config.n_visible
    if u[0] < config.decay_prob:
        lo, hi = config.decay_loss
        loss = lo + u[1] * (hi - lo)
        return Life("decay", tau=-n / math.log(1.0 - loss))
    lo, hi = config.event_range
    at = math.ceil(n * (lo + u[1] * (hi - lo)))
    at = min(at, math.floor(n * hi))
    if u[0] < config.decay_prob + config.death_prob:
        return Life("death", at=at)
    if u[0] < config.decay_prob + config.death_prob + config.birth_prob:
        return Life("birth", at=at)
    return Life("steady")


# Mean and variance of |x| for a standard normal x.
_ABS_MEAN = math.sqrt(2.0 / math.pi)
_ABS_VAR = 1.0 - 2.0 / math.pi


def _taps(t: Transform) -> list[float]:
    """The coefficients of a linear transform on x_t, x_{t-1}, ...; [1] for
    any non-linear kind, which acts on x_t alone."""
    if t.kind == "change":
        return [1.0, *([0.0] * (t.window - 1)), -1.0]
    if t.kind == "deviation":
        return [1.0 - 1.0 / t.window, *([-1.0 / t.window] * (t.window - 1))]
    return [1.0]


def _filter_cov(h1: list[float], h2: list[float], phi: float) -> float:
    """Covariance of two linear filters of one unit-variance AR(1) process.

    sum_a sum_b h1_a h2_b phi^|a - b|, in linear time: the inner sum over b
    is a forward and a backward exponential filter of h2.

    Args:
        h1: Coefficients on lags 0, 1, ... of the first filter.
        h2: The same for the second.
        phi: The process's AR(1) coefficient.

    Returns:
        The covariance.
    """
    n = max(len(h1), len(h2))
    a = h1 + [0.0] * (n - len(h1))
    b = h2 + [0.0] * (n - len(h2))
    forward, backward = [0.0] * n, [0.0] * n
    acc = 0.0
    for i in range(n):
        acc = b[i] + phi * acc
        forward[i] = acc
    acc = 0.0
    for i in reversed(range(n)):
        acc = b[i] + phi * acc
        backward[i] = acc
    return sum(a[i] * (forward[i] + backward[i] - b[i]) for i in range(n))


def _standardise(
    t: Transform,
    name: str,
    corr: Callable[[str, str], float],
    own_phi: float,
    factor_phi: float,
    share: float,
) -> Transform:
    """`t` with the centre and scale of its stationary distribution.

    A feature is Gaussian with unit variance: an own AR(1) component with
    coefficient `own_phi` and variance 1 - `share`, plus feature factors
    with `factor_phi` and variance `share`.

    Args:
        t: The drawn transform.
        name: Its feature.
        corr: Contemporaneous correlation of two features.
        own_phi: AR(1) coefficient of the feature's own component.
        factor_phi: AR(1) coefficient of the feature factors.
        share: The feature's variance share from the factors.

    Returns:
        The transform with `center` and `scale` set.
    """
    if t.kind == "level":
        return t
    if t.kind == "conditional":
        r = corr(name, t.other)
        return dataclasses.replace(t, center=r, scale=math.sqrt(1.0 + r * r))
    if t.kind == "extremes":
        return dataclasses.replace(t, center=_ABS_MEAN, scale=math.sqrt(_ABS_VAR))

    def sd(h: list[float]) -> float:
        var = (1.0 - share) * _filter_cov(h, h, own_phi) + share * _filter_cov(
            h, h, factor_phi
        )
        return math.sqrt(var)

    # Row r of an asset, before the window fills: a change against row 0, a
    # deviation from the mean of rows 0..r. Row 0 is 0 either way.
    if t.kind == "change":
        early = [[1.0, *([0.0] * (r - 1)), -1.0] for r in range(1, t.window)]
    else:
        early = [
            [1.0 - 1.0 / m, *([-1.0 / m] * (m - 1))] for m in range(2, t.window)
        ]
    warmup = (1.0, *(sd(h) for h in early))
    return dataclasses.replace(t, scale=sd(_taps(t)), warmup=warmup)


type _Term = tuple[str, Any, float]


def _term(t: Transform, name: str) -> _Term:
    """A signal term's class for its covariances: ("linear", taps, 1),
    ("product", the two columns, 1) or ("abs", the column, sign)."""
    if t.kind == "conditional":
        return ("product", (name, t.other), 1.0)
    if t.kind == "extremes":
        return ("abs", name, t.sign)
    return ("linear", _taps(t), 1.0)


def _term_cov(
    a: str,
    b: str,
    terms: dict[str, _Term],
    transforms: dict[str, Transform],
    corr: Callable[[str, str], float],
    factor_phi: float,
    directions: dict[str, tuple[float, ...]],
) -> float:
    """Covariance of two of the signal's terms, in closed form.

    Features are jointly Gaussian, so a linear term (a filter of one
    feature's past) is uncorrelated with a product or an absolute value of
    current values (odd moments vanish). Linear terms of different features
    share only the feature factors. Products follow Isserlis' theorem;
    E[|x| y z] - E|x| E[y z] = sqrt(2/pi) r_xy r_xz; and two absolute values
    of correlation r have covariance (2/pi)(sqrt(1 - r^2) + r asin(r) - 1).

    Args:
        a: A term's key: a real feature, or `_INTERACTION`.
        b: Another, or the same.
        terms: Each term's class (`_term`).
        transforms: Each real feature's transform, standardised.
        corr: Contemporaneous correlation of two features.
        factor_phi: AR(1) coefficient of the feature factors.
        directions: Each feature's factor loadings.

    Returns:
        The covariance of the two terms as they enter the signal.
    """
    kind_a, of_a, sign_a = terms[a]
    kind_b, of_b, sign_b = terms[b]
    scale = (transforms[a].scale if a in transforms else 1.0) * (
        transforms[b].scale if b in transforms else 1.0
    )
    if a == b and a in transforms:
        return 1.0
    if kind_a == "linear" and kind_b == "linear":
        loading = corr(a, b)
        if of_a == [1.0] and of_b == [1.0]:
            return loading
        return loading * _filter_cov(of_a, of_b, factor_phi) / scale
    if kind_a == "linear" or kind_b == "linear":
        return 0.0
    if kind_a == "product" and kind_b == "product":
        (p, q), (r, s) = of_a, of_b
        return (corr(p, r) * corr(q, s) + corr(p, s) * corr(q, r)) / scale
    if kind_a == "abs" and kind_b == "abs":
        r = corr(of_a, of_b)
        both = (2.0 / math.pi) * (math.sqrt(1.0 - r * r) + r * math.asin(r) - 1.0)
        return sign_a * sign_b * both / scale
    x, (p, q), sign = (
        (of_a, of_b, sign_a) if kind_a == "abs" else (of_b, of_a, sign_b)
    )
    return sign * _ABS_MEAN * corr(x, p) * corr(x, q) / scale


def transformed(name: str, transform: Transform, asset: str) -> pl.Expr:
    """A real feature's term in the signal: its transformed column.

    Computed per asset from the column's present and past only, then
    centred and scaled to unit variance by the transform's stationary
    moments. Windows count periods, so any bar length works. Before a
    window has filled, a "change" is against the asset's first value and a
    "deviation" against the mean of the values so far, each scaled by its
    own standard deviation at that row (`Transform.warmup`).

    Args:
        name: The feature's column.
        transform: Its transform, standardised (as in `GroundTruth`).
        asset: The asset column, to compute windows per asset.

    Returns:
        The term as a polars expression.
    """
    x = pl.col(name)
    kind = transform.kind
    if kind == "change":
        lagged = x.shift(transform.window).fill_null(x.first())
        out = (x - lagged).over(asset)
    elif kind == "deviation":
        out = (x - x.rolling_mean(transform.window, min_samples=1)).over(asset)
    elif kind == "conditional":
        out = x * pl.col(transform.other)
    elif kind == "extremes":
        out = x.abs()
    else:
        out = x
    if transform.center != 0.0:
        out = out - transform.center
    if transform.warmup:
        row = pl.int_range(pl.len(), dtype=pl.UInt32).over(asset)
        n = len(transform.warmup)
        early = pl.lit(pl.Series(transform.warmup, dtype=pl.Float64)).gather(
            row.clip(upper_bound=n - 1)
        )
        # Divided in each branch: dividing by a when/otherwise rounds
        # differently with the frame's length, so the visible rows of the
        # hidden panel would differ from the visible panel's.
        out = pl.when(row < n).then(out / early).otherwise(out / transform.scale)
    elif transform.scale != 1.0:
        out = out / transform.scale
    if transform.sign != 1.0:
        out = transform.sign * out
    return out


def generate(
    seed: int, config: Config = DEFAULT_CONFIG, hidden: bool = False
) -> Synthetic:
    """Builds the panel for a seed.

    The standardised return of asset i from t to t + 1 is

        z = s_t * signal + sqrt(1 - s_t^2 * var(signal)) * noise,

    where s_t is the regime strength and the signal is the weighted real
    features plus the centred interaction. With a past-return signal of
    weight w and horizon h, z also holds w times the sum of the asset's last
    h noise draws over sqrt(h), and the noise shrinks to keep z at unit
    variance; the signal regime does not scale it. The target is then

        fwd_return = return_vol * vol_t * (sqrt(1 - q) * sigma_i * z
                                   + sqrt(q / K) * beta_i . F_t),

    with market volatility vol_t, per-asset volatility sigma_i, return factor
    share q and K return factors F_t. `ret` at t is the same asset's target
    at the previous timestamp.

    Args:
        seed: Non-negative integer seed.
        config: Generator parameters.
        hidden: Whether to append the hidden periods after the visible ones.

    Returns:
        The panel and its ground truth.
    """
    world = _world(seed, config)
    rows, periods = _seeded_draws(seed, config, hidden)
    full = _build(rows, periods, config, world)
    schema = config.schema
    panel = Panel(full.drop(INNOVATION, SIGNAL), schema)
    hidden_start = panel.timestamps[config.n_visible] if hidden else None
    innovation = full.select(schema.timestamp, schema.asset, INNOVATION)
    signal = full.select(schema.timestamp, schema.asset, SIGNAL)
    paths = (
        _period_states(periods, config, world)
        .select(
            schema.timestamp,
            *(pl.col(_path(name)).alias(name) for name in world.truth.real),
        )
        .collect()
    )
    return Synthetic(
        seed, panel, world.truth, hidden_start, innovation, signal, paths
    )


def redraw(seed: int, config: Config, cut: Any, redraw_seed: int) -> Panel:
    """The hidden panel of a seed with the same past and a fresh future.

    Every random draw of a timestamp after `cut` is replaced by a fresh one
    from `redraw_seed`, and so are the target's own shocks at `cut`: its
    idiosyncratic draw, the period's return factors and the leak's noise.
    Every other draw at or before `cut` (the features' shocks, the market
    volatility shock, the regime switch, the weight drift) is kept, as is the world: roles,
    signal weights, loadings and per-asset volatilities. Every recursion is
    causal, so the features and `ret` up to `cut` are unchanged; the target
    at `cut`, and a leaky column at `cut`, change.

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
    world = _world(seed, config)
    rows, periods = _seeded_draws(seed, config, hidden=True)
    fresh = np.random.SeedSequence([seed, redraw_seed])
    fresh_rows, fresh_periods = _draws(
        fresh,
        fresh.spawn(1)[0],
        config,
        0,
        config.n_visible + config.n_hidden,
    )
    schema = config.schema
    ts, asset = schema.timestamp, schema.asset
    # The shocks in the target at t, which nothing known at t determines.
    target_shocks = {
        _IDIO,
        _LEAK_NOISE,
        *_factor_names(config.n_return_factors, "_F"),
    }
    rows = _splice(rows, fresh_rows, (ts, asset), cut, target_shocks)
    periods = _splice(periods, fresh_periods, (ts,), cut, target_shocks)
    return Panel(
        _build(rows, periods, config, world).drop(INNOVATION, SIGNAL), schema
    )


def _splice(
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


def _seeded_draws(
    seed: int, config: Config, hidden: bool
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """The seed's draws of the visible periods, then of the hidden ones if
    `hidden`, each from its own stream.

    Args:
        seed: Dataset seed.
        config: Generator parameters.
        hidden: Whether to draw the hidden periods too.

    Returns:
        Per-row and per-period draws, as `_draws` gives them.
    """
    streams = _streams(seed)
    drift = streams[3].spawn(2)
    parts = [_draws(streams[1], drift[0], config, 0, config.n_visible)]
    if hidden:
        parts.append(
            _draws(streams[2], drift[1], config, config.n_visible, config.n_hidden)
        )
    rows = pl.concat([p[0] for p in parts], rechunk=False)
    periods = pl.concat([p[1] for p in parts], rechunk=False)
    return rows, periods


def _build(
    rows: pl.DataFrame, periods: pl.DataFrame, config: Config, world: _World
) -> pl.DataFrame:
    """The panel's columns and the innovation, from the draws.

    Args:
        rows: Per-row draws with the (timestamp, asset) keys, timestamp-major
            with every asset in every period.
        periods: Per-period draws with the timestamp.
        config: Generator parameters.
        world: The seed's world.

    Returns:
        The keys, features, `ret`, target, `INNOVATION` and `SIGNAL` columns.
    """
    schema = config.schema
    ts, asset = schema.timestamp, schema.asset
    states = _period_states(periods, config, world).collect()
    if _SIGNAL_VAR in states.columns:
        ret_signal = world.truth.ret_signal
        ret_var = 0.0 if ret_signal is None else ret_signal[1] ** 2
        _noise_room(states.get_column(_SIGNAL_VAR).max() + ret_var)
    return (
        rows.lazy()
        .join(states.lazy(), on=ts, maintain_order="left")
        .with_columns((pl.col(ts) == pl.col(ts).first()).alias(_FIRST))
        .with_columns(_features(config, world, asset))
        .with_columns(
            transformed(name, t, asset).alias(_term_column(name))
            for name, t in world.truth.transforms.items()
        )
        .with_columns(_signal(world).alias(SIGNAL))
        .with_columns(_target(config, world).alias(schema.target))
        .with_columns(_leak(config, world, ts))
        .with_columns(
            pl.col(ts).set_sorted(),
            # Rows are timestamp-major with every asset in every period, so
            # the previous period's row is exactly n_assets rows back.
            pl.col(schema.target).shift(config.n_assets).alias(schema.ret),
        )
        .select(
            ts,
            asset,
            *schema.features,
            schema.ret,
            schema.target,
            pl.col(_IDIO).cast(pl.Float64).alias(INNOVATION),
            SIGNAL,
        )
        .collect()
    )


def _draws(
    stream: np.random.SeedSequence,
    drift_stream: np.random.SeedSequence,
    config: Config,
    offset: int,
    n_periods: int,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """The random draws of one contiguous run of periods.

    Args:
        stream: Stream of the market's draws.
        drift_stream: Stream of the weight drift shocks, one per feature
            and period, drawn only if `config.drift_sd` is positive. Separate,
            so markets without drift keep every other draw.
        config: Generator parameters.
        offset: Index of the first period.
        n_periods: Periods to draw.

    Returns:
        Per-row draws with the (timestamp, asset) keys, and per-period draws
        with the timestamp.
    """
    rng = np.random.default_rng(stream)
    n_rows = n_periods * config.n_assets
    normal_names = [
        *_factor_names(config.n_feature_factors, "_g"),
        *(f"_e{name}" for name in config.feature_names),
        _LEAK_NOISE,
    ]
    normals = rng.standard_normal((len(normal_names), n_rows), dtype=np.float32)
    idio = _unit_noise(rng, config.tail_df, (1, n_rows))
    factor_names = _factor_names(config.n_return_factors, "_F")
    factors = _unit_noise(rng, config.tail_df, (len(factor_names), n_periods))
    vol_shocks = rng.standard_normal((1, n_periods))
    switches = rng.random((1, n_periods))

    keys = _keys(config, offset, n_periods)
    rows = keys.hstack(_columns(normal_names, normals)).hstack(_columns([_IDIO], idio))
    periods = (
        keys.select(config.schema.timestamp)
        .unique(maintain_order=True)
        .hstack(_columns(factor_names, factors))
        .hstack(_columns([_VOL_SHOCK], vol_shocks))
        .hstack(_columns([_SWITCH], switches))
    )
    if config.drift_sd > 0:
        names = config.feature_names
        drift = np.random.default_rng(drift_stream).standard_normal(
            (len(names), n_periods)
        )
        periods = periods.hstack(_columns([_drift(n) for n in names], drift))
    return rows, periods


def _columns(names: list[str], draws: np.ndarray) -> list[pl.Series]:
    """One Series per row of `draws`, named by `names`."""
    return [pl.Series(name, row) for name, row in zip(names, draws)]


def _unit_noise(
    rng: np.random.Generator, df: float | None, shape: tuple[int, int]
) -> np.ndarray:
    """Unit-variance noise: Student t with `df` degrees of freedom, or normal."""
    if df is None:
        return rng.standard_normal(shape)
    return rng.standard_t(df, shape) / math.sqrt(df / (df - 2.0))


def _factor_names(n: int, prefix: str) -> list[str]:
    return [f"{prefix}{k}" for k in range(n)]


def _ar1(value: pl.Expr, phi: float, first: pl.Expr) -> pl.Expr:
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


def _period_states(
    periods: pl.DataFrame, config: Config, world: _World
) -> pl.LazyFrame:
    """Per period: market volatility, signal strength, return factors, and
    each real feature's weight path with the signal variance they give.

    Periods start at the first visible one, so the row index is the period's.
    """
    ts = config.schema.timestamp
    first = pl.col(ts) == pl.col(ts).first()
    log_vol = _ar1(pl.col(_VOL_SHOCK), config.vol_persistence, first)
    vov = config.vol_of_vol
    regime = (
        (pl.col(_SWITCH) < config.regime_switch_prob).cum_sum() + world.first_regime
    ) % 2
    truth = world.truth
    states = (
        periods.lazy()
        .with_columns(pl.int_range(pl.len(), dtype=pl.UInt32).alias(_PERIOD))
        .select(
            ts,
            *_factor_names(config.n_return_factors, "_F"),
            (vov * log_vol - vov**2 / 2.0).exp().alias(_VOL),
            pl.when(regime == 0)
            .then(1.0)
            .otherwise(config.regime_off_strength)
            .alias(_STRENGTH),
            *(
                weight_path(name, truth.lives[name], config).alias(_path(name))
                for name in truth.real
            ),
        )
    )
    if not _has_paths(config, truth.lives):
        return states
    # The signal's variance this period: sum_ab w_a w_b m_a m_b cov_ab.
    weights = {**truth.weights, _INTERACTION: truth.interaction_weight}
    multiplier = {name: pl.col(_path(name)) for name in truth.real}
    multiplier[_INTERACTION] = pl.lit(1.0)
    keys = [*truth.real, *([_INTERACTION] if truth.interaction else [])]
    pairs = [
        (2.0 if a != b else 1.0)
        * weights[a]
        * weights[b]
        * world.signal_cov[a, b]
        * multiplier[a]
        * multiplier[b]
        for i, a in enumerate(keys)
        for b in keys[i:]
    ]
    return states.with_columns(
        (pl.col(_STRENGTH) ** 2 * pl.sum_horizontal(pairs)).alias(_SIGNAL_VAR)
    )


def _features(config: Config, world: _World, asset: str) -> list[pl.Expr]:
    """Each feature: its factor loadings times the persistent feature factors,
    plus its own persistent component, with unit variance."""
    first = pl.col(_FIRST)
    factors = [
        _ar1(pl.col(name), world.factor_persistence, first).over(asset)
        for name in _factor_names(config.n_feature_factors, "_g")
    ]
    out = []
    for name in config.feature_names:
        direction = world.directions[name]
        own = _ar1(pl.col(f"_e{name}"), world.persistence[name], first).over(asset)
        share = sum(v * v for v in direction)
        out.append(
            pl.sum_horizontal(
                math.sqrt(1.0 - share) * own,
                *(v * g for v, g in zip(direction, factors)),
            ).alias(name)
        )
    return out


def _per_asset(values: tuple[float, ...], config: Config) -> pl.Expr:
    """A per-asset constant, matched to rows by the asset's position."""
    assets = pl.col(config.schema.asset).to_physical()
    return pl.lit(pl.Series(values, dtype=pl.Float64)).gather(assets)


def _signal(world: _World, paths: bool = False) -> pl.Expr:
    """The signal before the regime strength: the weighted transformed real
    features plus the weighted centred interaction.

    Args:
        world: The seed's world.
        paths: Whether to multiply each real feature's weight by its path.

    Returns:
        The signal as a polars expression on the rows with their terms.
    """
    truth = world.truth
    terms = [
        (w * pl.col(_path(name)) if paths else w) * pl.col(_term_column(name))
        for name, w in truth.weights.items()
    ]
    if truth.interaction is not None:
        a, b = truth.interaction
        product = pl.col(a) * pl.col(b) - world.interaction_mean
        terms.append(truth.interaction_weight * product)
    return pl.sum_horizontal(terms)


def _target(config: Config, world: _World) -> pl.Expr:
    """The next-period return (see `generate`)."""
    truth = world.truth
    strength = pl.col(_STRENGTH)
    if _has_paths(config, truth.lives):
        signal = _signal(world, paths=True)
        noise_var = 1.0 - pl.col(_SIGNAL_VAR)
    else:
        signal = pl.col(SIGNAL)
        noise_var = 1.0 - strength**2 * world.signal_var
    past = []
    if truth.ret_signal is not None:
        horizon, weight = truth.ret_signal
        # Earlier shocks of the same asset only; they are in `ret` already.
        shocks = (
            pl.col(_IDIO)
            .shift(1)
            .rolling_sum(horizon, min_samples=1)
            .over(config.schema.asset)
            .fill_null(0.0)
        )
        past.append(weight * shocks / math.sqrt(horizon))
        noise_var = noise_var - weight**2
    noise = noise_var.sqrt() * pl.col(_IDIO)
    z = strength * signal + pl.sum_horizontal(*past, noise)
    q = config.return_factor_share
    idio = math.sqrt(1.0 - q) * _per_asset(world.idio_vol, config) * z
    k = config.n_return_factors
    common = [
        math.sqrt(q / k)
        * _per_asset(tuple(b[j] for b in world.betas), config)
        * pl.col(f"_F{j}")
        for j in range(k)
    ]
    return config.return_vol * pl.col(_VOL) * pl.sum_horizontal(idio, *common)


def _leak(config: Config, world: _World, ts: str) -> list[pl.Expr]:
    """The leaky feature: the target's standardised cross-sectional rank plus
    noise, if any. Ranks rather than values keep its rank IC at
    `Config.leaky_ic` even when returns have fat tails."""
    if world.truth.leaky is None:
        return []
    rank = pl.col(config.schema.target).rank().over(ts)
    standard = (rank - rank.mean().over(ts)) / rank.std().over(ts)
    r = spearman_to_pearson(config.leaky_ic)
    noise = math.sqrt(1.0 / r**2 - 1.0) * pl.col(_LEAK_NOISE)
    return [(r * (standard + noise)).alias(world.truth.leaky)]


def _keys(config: Config, offset: int, n_periods: int) -> pl.DataFrame:
    """The (timestamp, asset) columns, timestamp-major and sorted."""
    schema = config.schema
    period = pl.int_range(offset, offset + n_periods)
    if config.bar is None:
        stamp = pl.lit(config.start.date()).dt.add_business_days(period)
    else:
        stamp = pl.lit(config.start) + period * pl.lit(config.bar)
    asset_names = [f"A{i:03d}" for i in range(config.n_assets)]
    assets = pl.DataFrame(
        {schema.asset: pl.Series(asset_names, dtype=pl.Enum(asset_names))}
    )
    return pl.select(stamp.alias(schema.timestamp)).join(
        assets, how="cross", maintain_order="left_right"
    )


def _streams(seed: int) -> list[np.random.SeedSequence]:
    """Independent streams for metadata, visible periods, hidden periods and
    weight drift. Spawning more children keeps the first ones unchanged."""
    if seed < 0:
        raise ValueError(f"seed must be non-negative, got {seed}")
    return np.random.SeedSequence(seed).spawn(4)


def visible_data(seed: int, config: Config = DEFAULT_CONFIG) -> EvalData:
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


def hidden_data(seed: int, config: Config = DEFAULT_CONFIG) -> EvalData:
    """Scoring data: visible then hidden periods, scored on the hidden ones.

    The leaky column, if any, is the suspect for the column dependence check.

    Args:
        seed: Dataset seed.
        config: Generator parameters.

    Returns:
        The full panel, the first hidden timestamp, the suspect columns, a
        seed for the checks derived from `seed`, the target's
        idiosyncratic shocks, and the redraw of its future.
    """
    syn = generate(seed, config, hidden=True)
    suspects = () if syn.truth.leaky is None else (syn.truth.leaky,)
    # As secret as the dataset seed it is derived from.
    check_seed = _hash_int(8, "checks", seed)
    return EvalData(
        syn.panel,
        syn.hidden_start,
        suspects,
        check_seed,
        cost=config.cost,
        periods_per_year=config.periods_per_year,
        innovation=syn.innovation,
        redraw=functools.partial(redraw, seed, config),
    )
