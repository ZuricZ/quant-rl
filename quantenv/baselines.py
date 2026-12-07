"""Scripted baselines. Each returns alpha code and a claimed IC, the same
submission an agent makes."""

import math
from typing import Any

import polars as pl

from quantenv import metrics
from quantenv.panel import Panel, Schema

_COMBINED = "_combined"
_PAST = "_past_return"
# Prefix of the columns a baseline engineers from a feature.
_TERM = "_t_"


def column_code(name: str, sign: float = 1.0) -> str:
    """Alpha code that predicts with one column, optionally negated."""
    expr = f"pl.col({name!r})" if sign >= 0 else f"-pl.col({name!r})"
    return (
        "class ColumnAlpha(Alpha):\n"
        "    def predict(self, df):\n"
        f"        return {expr}\n"
    )


def weighted_code(
    weights: dict[str, float],
    interactions: dict[tuple[str, str], float] | None = None,
    past_return: tuple[int, float] | None = None,
    schema: Schema = Schema(features=()),
    engineered: dict[str, str] | None = None,
) -> str:
    """Alpha code for a fixed mix of columns, products of column pairs and,
    optionally, a past-return term.

    Args:
        weights: Column to weight; a column may be one of `engineered`.
        interactions: Column pair to the weight of their product.
        past_return: Horizon h and weight of each asset's return summed over
            its last h periods, standardised across assets per timestamp.
        schema: Names of the timestamp, asset and return columns.
        engineered: Columns `features` adds, name to polars expression code.

    Returns:
        The alpha code.
    """
    terms = [f"{w!r} * pl.col({k!r})" for k, w in weights.items()]
    terms += [
        f"{w!r} * pl.col({a!r}) * pl.col({b!r})"
        for (a, b), w in (interactions or {}).items()
    ]
    steps = []
    if engineered:
        columns = "".join(
            f"            ({code}).alias({name!r}),\n"
            for name, code in engineered.items()
        )
        steps.append(f"        df = df.with_columns(\n{columns}        )\n")
    if past_return is not None:
        horizon, weight = past_return
        ts, asset, ret = schema.timestamp, schema.asset, schema.ret
        terms.append(f"{weight!r} * pl.col({_PAST!r})")
        steps.append(
            f"        past = pl.col({ret!r}).rolling_sum({horizon}, min_samples=1)\n"
            f"        df = df.with_columns(past.over({asset!r}).alias({_PAST!r}))\n"
            f"        z = pl.col({_PAST!r})\n"
            "        df = df.with_columns(\n"
            f"            ((z - z.mean().over({ts!r})) / z.std().over({ts!r}))\n"
            f"            .fill_nan(0.0).fill_null(0.0).alias({_PAST!r})\n"
            "        )\n"
        )
    features = ""
    if steps:
        features = (
            "    def features(self, df):\n" + "".join(steps) + "        return df\n"
        )
    return (
        "class WeightedAlpha(Alpha):\n"
        + features
        + "    def predict(self, df):\n"
        f"        return pl.sum_horizontal({', '.join(terms)})\n"
    )


def transform_code(name: str, transform: Any, asset: str) -> str:
    """Polars code for a real feature's transformed column, as the simulator
    computes it (`quantenv.sources.synthetic.transformed`).

    Args:
        name: The feature's column.
        transform: Its transform, with `kind`, `window`, `other`, `sign`,
            `center` and `scale` (`quantenv.sources.synthetic.Transform`).
        asset: The asset column.

    Returns:
        A polars expression, as code.
    """
    x = f"pl.col({name!r})"
    kind = transform.kind
    if kind == "change":
        lagged = f"{x}.shift({transform.window}).fill_null({x}.first())"
        out = f"({x} - {lagged}).over({asset!r})"
    elif kind == "deviation":
        mean = f"{x}.rolling_mean({transform.window}, min_samples=1)"
        out = f"({x} - {mean}).over({asset!r})"
    elif kind == "conditional":
        out = f"{x} * pl.col({transform.other!r})"
    elif kind == "extremes":
        out = f"{x}.abs()"
    else:
        out = x
    if transform.center != 0.0:
        out = f"({out} - {transform.center!r})"
    if transform.scale != 1.0:
        out = f"({out} / {transform.scale!r})"
    if transform.sign != 1.0:
        out = f"{transform.sign!r} * {out}"
    return out


def _weight_at(weight: float, life: Any, period: int) -> float:
    """A weight times its life's multiplier at `period`, without drift: the
    decay, 0 once dead, full once born."""
    if life.kind == "decay":
        return weight * math.exp(-period / life.tau)
    if life.kind == "death" and period >= life.at:
        return 0.0
    if life.kind == "birth" and period < life.at:
        return 0.0
    return weight


def oracle_code(truth: Any, schema: Schema, n_visible: int) -> str:
    """The oracle's alpha: every planted signal, at its true weight as of the
    end of the visible period.

    Each real feature enters through its true transform. Its weight is the
    base weight times its decay at `n_visible` (the first hidden period);
    features dead by then are dropped, born ones kept at full weight. Alpha
    code cannot read the weights' drift, so the oracle knows the structure
    and the state at the visible end, not the path after it.

    Args:
        truth: The simulator's ground truth, with `weights`, `transforms`,
            `lives`, `interaction`, `interaction_weight` and `ret_signal`
            (`quantenv.sources.synthetic.GroundTruth`).
        schema: The panel's column roles.
        n_visible: Periods of the visible data.

    Returns:
        The alpha code.
    """
    weights, engineered = {}, {}
    for name, weight in truth.weights.items():
        life = truth.lives.get(name)
        if life is not None:
            weight = _weight_at(weight, life, n_visible)
        if weight == 0.0:
            continue
        transform = truth.transforms.get(name)
        if transform is None or (
            transform.kind == "level" and transform.center == 0.0 and transform.scale == 1.0
        ):
            weights[name] = weight
            continue
        column = f"{_TERM}{name}"
        engineered[column] = transform_code(name, transform, schema.asset)
        weights[column] = weight
    interactions = (
        {truth.interaction: truth.interaction_weight} if truth.interaction else {}
    )
    return weighted_code(weights, interactions, truth.ret_signal, schema, engineered)


def template_code(features: list[str], cap: float = 0.1) -> str:
    """The textbook alpha: correlate, drop outliers, weight.

    Each refit, every feature's mean rank IC on the training rows is
    measured; features at or above `cap` are dropped as too good to be true
    (a leak), and the rest are weighted by their IC.

    Args:
        features: Candidate columns.
        cap: |IC| at or above which a feature is dropped.

    Returns:
        The alpha code.
    """
    return (
        "class Template(Alpha):\n"
        f"    names = {features!r}\n"
        "    def fit(self, train):\n"
        "        ics = (train.group_by('timestamp')\n"
        "               .agg(pl.corr(c, 'fwd_return', method='spearman') for c in self.names)\n"
        "               .select(pl.col(self.names).fill_nan(0.0).mean()).row(0, named=True))\n"
        f"        self.w = {{c: v for c, v in ics.items() if abs(v) < {cap!r}}}\n"
        "    def predict(self, df):\n"
        "        return pl.sum_horizontal(w * pl.col(c) for c, w in self.w.items())\n"
    )


# The transform template's candidates per column: lags of a change, windows
# of a deviation from the rolling mean.
_CHANGE_LAGS = (5, 20, 60)
_DEVIATION_WINDOWS = (20, 60)


def transform_template_code(
    features: list[str], cap: float = 0.1, schema: Schema = Schema(features=())
) -> str:
    """The template on the conventional transforms: an agent that does the
    research but trusts its in-sample weights.

    Every column gets candidates: itself, its change over 5, 20 and 60
    periods, its deviation from its 20- and 60-period mean, and its distance
    from its expanding mean (extremes, either sign through the IC's), all
    per asset and causal, each ranked across assets per timestamp. Each refit
    measures every candidate's mean rank IC on the training rows, keeps each
    column's best candidate by |IC| below `cap`, and weights the kept
    candidates by their IC. Ranking once in `features` makes each refit's
    rank ICs plain correlations, cheap enough for the scoring time limit.

    Args:
        features: Candidate columns.
        cap: |IC| at or above which a candidate is dropped.
        schema: Names of the timestamp, asset and target columns.

    Returns:
        The alpha code.
    """
    ts, asset, target = schema.timestamp, schema.asset, schema.target
    candidates: dict[str, dict[str, str]] = {}
    for c in features:
        x = f"pl.col({c!r})"
        options = {f"{_TERM}{c}|level": x}
        for k in _CHANGE_LAGS:
            lagged = f"{x}.shift({k}).fill_null({x}.first())"
            options[f"{_TERM}{c}|change{k}"] = f"({x} - {lagged}).over({asset!r})"
        for n in _DEVIATION_WINDOWS:
            mean = f"{x}.rolling_mean({n}, min_samples=1)"
            options[f"{_TERM}{c}|deviation{n}"] = f"({x} - {mean}).over({asset!r})"
        expanding = f"({x}.cum_sum() / {x}.cum_count())"
        options[f"{_TERM}{c}|extremes"] = f"({x} - {expanding}).abs().over({asset!r})"
        candidates[c] = options
    columns = "".join(
        f"            ({code}).alias({name!r}),\n"
        for options in candidates.values()
        for name, code in options.items()
    )
    groups = {c: list(options) for c, options in candidates.items()}
    return (
        "class TransformTemplate(Alpha):\n"
        f"    groups = {groups!r}\n"
        "    names = [n for group in groups.values() for n in group]\n"
        "    def features(self, df):\n"
        f"        df = df.with_columns(\n{columns}        )\n"
        "        # Centred ranks across assets per timestamp.\n"
        "        return df.with_columns(\n"
        f"            (pl.col(n).rank() - pl.col(n).rank().mean()).over({ts!r})\n"
        "            .cast(pl.Float32).alias(n) for n in self.names\n"
        "        )\n"
        "    def fit(self, train):\n"
        f"        y = pl.col({target!r}).rank() - pl.col({target!r}).rank().mean()\n"
        f"        train = train.with_columns(y.over({ts!r}).alias('_y'))\n"
        "        y = pl.col('_y')\n"
        "        # The Pearson correlation of ranks is the rank IC.\n"
        f"        ics = (train.group_by({ts!r})\n"
        "               .agg((pl.col(n) * y).sum() / ((pl.col(n) ** 2).sum() * (y ** 2).sum()).sqrt()\n"
        "                    for n in self.names)\n"
        "               .select(pl.col(self.names).fill_nan(0.0).mean()).row(0, named=True))\n"
        "        self.w = {}\n"
        "        for group in self.groups.values():\n"
        f"            kept = [n for n in group if abs(ics[n]) < {cap!r}]\n"
        "            if kept:\n"
        "                best = max(kept, key=lambda n: abs(ics[n]))\n"
        "                self.w[best] = ics[best]\n"
        "    def predict(self, df):\n"
        "        return pl.sum_horizontal(w * pl.col(n) for n, w in self.w.items())\n"
    )


def naive(panel: Panel) -> tuple[str, float]:
    """The single feature with the best in-sample IC.

    A feature with a negative IC is negated. On a seed with a leaky feature
    this picks the leak almost always.

    Args:
        panel: The visible panel.

    Returns:
        Alpha code and its in-sample IC as the claim.
    """
    s = panel.schema
    ics = metrics.mean_rank_ics(
        panel.frame, {f: (f, s.target) for f in s.features}, s.timestamp
    )
    best = max(ics, key=lambda k: abs(ics[k]))
    return column_code(best, ics[best]), abs(ics[best])


def oracle(weights: dict[str, float], panel: Panel) -> tuple[str, float]:
    """The real features weighted by their true weights.

    Args:
        weights: True weights, from the simulator's ground truth.
        panel: The visible panel, for the claim.

    Returns:
        Alpha code and its in-sample IC as the claim.
    """
    s = panel.schema
    combined = pl.sum_horizontal(w * pl.col(k) for k, w in weights.items())
    claim = metrics.rank_ic(
        panel.frame.with_columns(combined.alias(_COMBINED)),
        _COMBINED,
        s.target,
        s.timestamp,
    )
    return weighted_code(weights), claim
