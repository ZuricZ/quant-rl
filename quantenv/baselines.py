"""Scripted baselines. Each returns alpha code and a claimed IC, the same
submission an agent makes."""

from typing import Any

import polars as pl

from quantenv import metrics, walkforward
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


def oracle_code(truth: Any, schema: Schema, n_visible: int) -> str:
    """The oracle's alpha: every planted signal, at its true weight as of the
    end of the visible period.

    A ground truth that writes its own oracle, with a method
    `oracle_code(schema, n_visible)` (`quantenv.sources.economic.Truth`),
    is asked for it. Otherwise each real feature enters through its true
    transform. Its weight is the base weight times its decay at `n_visible`
    (the first hidden period); features dead by then are dropped, born ones
    kept at full weight. Alpha code cannot read the weights' drift, so the
    oracle knows the structure and the state at the visible end, not the
    path after it.

    Args:
        truth: The simulator's ground truth, with `weights`, `transforms`
            (each with `code(name, asset)`), `lives` (each with
            `multiplier(period)`), `interaction`, `interaction_weight` and
            `ret_signal` (`quantenv.sources.synthetic.GroundTruth`).
        schema: The panel's column roles.
        n_visible: Periods of the visible data.

    Returns:
        The alpha code.
    """
    if hasattr(truth, "oracle_code"):
        return truth.oracle_code(schema, n_visible)
    weights, engineered = {}, {}
    for name, weight in truth.weights.items():
        life = truth.lives.get(name)
        if life is not None:
            weight *= life.multiplier(n_visible)
        if weight == 0.0:
            continue
        transform = truth.transforms.get(name)
        code = f"pl.col({name!r})" if transform is None else transform.code(
            name, schema.asset
        )
        if code == f"pl.col({name!r})":
            weights[name] = weight
            continue
        column = f"{_TERM}{name}"
        engineered[column] = code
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


# The candidates of the transform and ridge templates, per column: lags of a
# change, windows of a deviation from the rolling mean.
_CHANGE_LAGS = (5, 20, 60)
_DEVIATION_WINDOWS = (20, 60)

# The ridge template's penalty: a prior that each coefficient, on
# unit-variance ranks, is about the size of a good signal's IC (0.02), with
# noise variance 1, gives 1 / 0.02^2. Fixed, not tuned.
_RIDGE_PENALTY = 2500.0


def _candidates_code(features: list[str], schema: Schema) -> str:
    """The methods both templates share, as class-body code.

    `candidates` builds each column's conventional transforms; `features`
    adds every candidate as its unit-variance rank across assets per
    timestamp (`unit`), a missing value at the centre, 0; `rank_ics` gives
    each candidate's mean rank IC on the training rows. Ranking once in
    `features` makes each refit's rank IC a plain correlation, and puts
    every candidate on one scale for a regression. Ranking is most of the
    cost. `features` runs eagerly: in a lazy query the optimiser merges the
    candidates and their ranks into nested windows, which measured several
    times slower.

    Args:
        features: Candidate columns.
        schema: Names of the timestamp, asset and target columns.

    Returns:
        The methods' code, indented for a class body.
    """
    ts, asset = schema.timestamp, schema.asset
    return f"""    columns = {features!r}

    def candidates(self):
        \"\"\"Per column, its candidates by name, per asset and causal.\"\"\"
        out = {{}}
        for c in self.columns:
            x = pl.col(c)
            group = {{f"{_TERM}{{c}}|level": x}}
            for k in {_CHANGE_LAGS!r}:
                lagged = x.shift(k).fill_null(x.first())
                group[f"{_TERM}{{c}}|change{{k}}"] = (x - lagged).over({asset!r})
            for n in {_DEVIATION_WINDOWS!r}:
                mean = x.rolling_mean(n, min_samples=1)
                group[f"{_TERM}{{c}}|deviation{{n}}"] = (x - mean).over({asset!r})
            expanding = x.cum_sum() / x.cum_count()
            group[f"{_TERM}{{c}}|extremes"] = (x - expanding).abs().over({asset!r})
            out[c] = group
        return out

    @staticmethod
    def unit(x):
        \"\"\"`x` as a unit-variance rank across assets per timestamp, a
        missing value at the centre, 0.\"\"\"
        # A rank's mean is (n + 1) / 2 and its variance about n^2 / 12, so
        # (rank - (n + 1) / 2) / n * 12^0.5, written with one count.
        rank = ((x.rank() - 0.5) / x.count() - 0.5) * 12**0.5
        return rank.over({ts!r}).fill_null(0.0).cast(pl.Float32)

    def features(self, df):
        candidates = {{n: e for g in self.candidates().values() for n, e in g.items()}}
        return df.with_columns(e.alias(n) for n, e in candidates.items()).with_columns(
            self.unit(pl.col(list(candidates)))
        )

    def rank_ics(self, train):
        \"\"\"Each candidate's mean rank IC on the training rows.\"\"\"
        names = [n for g in self.candidates().values() for n in g]
        train = train.with_columns(self.unit(pl.col({schema.target!r})).alias("_y"))
        ics = (
            train.lazy()
            .group_by({ts!r})
            .agg(pl.corr(n, "_y") for n in names)
            .select(pl.col(names).fill_nan(0.0).fill_null(0.0).mean())
            .collect()
            .row(0, named=True)
        )
        return ics
"""


def transform_template_code(
    features: list[str], cap: float = 0.1, schema: Schema = Schema(features=())
) -> str:
    """The template on the conventional transforms: an agent that does the
    research but trusts its in-sample weights.

    Every column gets candidates: itself, its change over 5, 20 and 60
    periods, its deviation from its 20- and 60-period mean, and its distance
    from its expanding mean (extremes, either sign through the IC's), all
    per asset and causal, each a unit-variance rank across assets per
    timestamp. Each refit measures every candidate's mean rank IC on the
    training rows, takes each column's best candidate by |IC|, and weights
    it by its IC. A column whose best |IC| is at or above `cap` is dropped,
    every candidate of it: a leak shows through its weaker transforms too.

    Args:
        features: Candidate columns.
        cap: |IC| at or above which a candidate drops its whole column.
        schema: Names of the timestamp, asset and target columns.

    Returns:
        The alpha code.
    """
    return f"""class TransformTemplate(Alpha):
{_candidates_code(features, schema)}
    def fit(self, train):
        ics = self.rank_ics(train)
        self.w = {{}}
        for group in self.candidates().values():
            best = max(group, key=lambda n: abs(ics[n]))
            if abs(ics[best]) < {cap!r}:
                self.w[best] = ics[best]

    def predict(self, df):
        # The 0 keeps an empty sum, every column screened out, valid.
        return pl.sum_horizontal(pl.lit(0.0), *(w * pl.col(n) for n, w in self.w.items()))
"""


def ridge_template_code(
    features: list[str],
    cap: float = 0.1,
    schema: Schema = Schema(features=()),
    penalty: float = _RIDGE_PENALTY,
) -> str:
    """A ridge regression on the transform template's candidates: an agent
    that fits a model rather than weighting signals one at a time.

    The candidates and their unit-variance ranks are the transform
    template's. Each refit regresses the target's unit-variance rank on
    every candidate together, pooled over the training rows:
    w = (X'X + λI)^-1 X'y, with λ = `penalty`. Correlated candidates share
    their weight instead of each counting in full. A column is dropped
    first, every candidate of it, if any of its candidates has a mean rank
    IC (X'y / N, on unit-variance ranks) at or above `cap` in size: a leak,
    which a regression would load on, also through its weaker transforms.

    The fit is numpy on the training rows: polars has no linear solver, and
    polars-ds's `lin_reg` returned null on full-rank windows of this data.

    Args:
        features: Candidate columns.
        cap: |IC| at or above which a candidate drops its whole column.
        schema: Names of the timestamp, asset and target columns.
        penalty: The ridge penalty λ, on unit-variance ranks.

    Returns:
        The alpha code.
    """
    target = schema.target
    return f"""import numpy as np


class RidgeTemplate(Alpha):
{_candidates_code(features, schema)}
    def fit(self, train):
        groups = list(self.candidates().values())
        names = [n for g in groups for n in g]
        x = train.select(names).to_numpy()
        y = train.select(self.unit(pl.col({target!r}))).to_series().to_numpy()
        xty = x.T @ y
        # Every column has the same number of candidates, in order.
        ic = np.abs(xty / len(y)).reshape(len(groups), -1)
        kept = np.repeat(ic.max(axis=1) < {cap!r}, ic.shape[1])
        gram = (x.T @ x)[np.ix_(kept, kept)].astype(np.float64)
        gram[np.diag_indices_from(gram)] += {penalty!r}
        w = np.linalg.solve(gram, xty[kept].astype(np.float64))
        self.w = dict(zip((n for n, k in zip(names, kept) if k), w.tolist()))

    def predict(self, df):
        # The 0 keeps an empty sum, every column screened out, valid.
        return pl.sum_horizontal(pl.lit(0.0), *(w * pl.col(n) for n, w in self.w.items()))
"""


def numeric_features(panel: Panel) -> list[str]:
    """The panel's numeric features, in schema order: those a baseline can
    rank. Categorical ones, such as an Enum industry, are left out.

    Args:
        panel: A panel.

    Returns:
        The feature names.
    """
    return [f for f in panel.schema.features if panel.frame.schema[f].is_numeric()]


def naive(panel: Panel) -> tuple[str, float]:
    """The single numeric feature with the best in-sample IC.

    A feature with a negative IC is negated. On a seed with a leaky feature
    this picks the leak almost always. Categorical features, which have no
    rank, are skipped, and so are sparse ones, null on more rows than a
    submission may leave without a prediction (`walkforward.MAX_NULL_SHARE`),
    such as a column reported a few days a quarter.

    Args:
        panel: The visible panel.

    Returns:
        Alpha code and its in-sample IC as the claim.

    Raises:
        ValueError: If the panel has no numeric feature that is not sparse.
    """
    s = panel.schema
    numeric = numeric_features(panel)
    dense = (
        panel.frame.lazy()
        .select(pl.col(numeric).null_count() / pl.len())
        .unpivot()
        .filter(pl.col("value") <= walkforward.MAX_NULL_SHARE)
        .collect()
        .get_column("variable")
        .to_list()
    )
    if not dense:
        raise ValueError(
            "naive needs a feature to rank: no numeric feature among"
            f" {s.features} that is not sparse"
        )
    ics = metrics.mean_rank_ics(
        panel.frame, {f: (f, s.target) for f in dense}, s.timestamp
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
