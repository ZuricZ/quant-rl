"""Edge cases of the panel, generator, walk-forward, checks and scoring."""

import dataclasses
import datetime as dt
import functools
import math
import time

import numpy as np
import polars as pl
import pytest

from quantenv import baselines, checks, judge, metrics, reward, scoring, walkforward
from quantenv.panel import INNOVATION, EvalData, Panel, Schema, between, scrambled
from quantenv.alpha import Alpha, AlphaError, AlphaTimeout, compile_alpha
from quantenv.sources import synthetic
from conftest import SMALL_MARKET

SMALL = synthetic.Config(
    n_assets=50, n_visible=200, n_hidden=400, no_leak_prob=0.2
)
WF = walkforward.WalkForward()
SMALL_WF = walkforward.WalkForward(refit_every=50, window=50)
# IC 0.02, every Sharpe 0.
PERFORMANCE = metrics.Performance(1000, 0.02, *[0.0] * 6, 3, *[0.0] * 4)


def _local(code: str) -> walkforward.Local:
    return walkforward.Local(compile_alpha(code))


def _fires(
    name: str, evidence: checks.Evidence, thresholds: checks.Thresholds = checks.Thresholds()
) -> bool:
    """Whether the named check fires on its evidence, at the default thresholds."""
    return checks.BY_NAME[name].fires(evidence, thresholds)


def _predict_code(body: str) -> str:
    return f"class S(Alpha):\n    def predict(self, df):\n        return {body}\n"


def _ic(code: str, panel: Panel, wf: walkforward.WalkForward = WF) -> float:
    s = panel.schema
    run = walkforward.run(_local(code), panel, wf)
    frame = between(panel.frame, s.timestamp, run.start).with_columns(
        run.predictions.get_column(walkforward.PREDICTION)
    )
    return metrics.rank_ic(frame, walkforward.PREDICTION, s.target, s.timestamp)


@pytest.fixture(scope="module")
def data():
    return synthetic.generate(seed=1, config=synthetic.LEAKY)


# Panel.


def test_panel_rejects_unsorted_frame():
    frame = pl.DataFrame({"timestamp": [2, 1], "asset": ["a", "a"]})
    with pytest.raises(ValueError):
        Panel(frame, Schema(features=()))


@pytest.mark.parametrize(
    "timestamps, assets, problem",
    [
        ([1, 1, 2, 2], ["a", "a", "a", "b"], "duplicate"),
        ([1, 1, 2, 2], ["b", "a", "a", "b"], "assets out of order"),
        ([1, 1, 2], ["a", "b", "a"], "missing row"),
    ],
)
def test_panel_requires_a_dense_sorted_grid(timestamps, assets, problem):
    frame = pl.DataFrame({"timestamp": timestamps, "asset": assets})
    with pytest.raises(ValueError):
        Panel(frame, Schema(features=()))


def test_run_with_mostly_null_predictions_is_rejected(data):
    # Rank IC drops nulls, so an alpha could score only where it is confident.
    code = _predict_code(
        "pl.when(pl.col('f00') > 1.5).then(pl.col('f00')).otherwise(None)"
    )
    with pytest.raises(AlphaError, match="null"):
        walkforward.run(_local(code), data.panel, WF)


def test_until_is_a_prefix(data):
    cut = data.panel.timestamps[10]
    short = data.panel.until(cut)
    assert short.frame.height == 11 * 200
    assert short.frame.get_column("timestamp").max() == cut


# Generator.


def test_roles_partition_the_features():
    for seed in range(30):
        t = synthetic.ground_truth(seed, synthetic.LEAKY)
        names = set(t.real) | set(t.noise) | ({t.leaky} if t.leaky else set())
        assert names == set(synthetic.DEFAULT_CONFIG.feature_names)
        assert len(t.noise) == 16
        assert len(t.real) == (3 if t.leaky else 4)


def test_about_a_fifth_of_leaky_seeds_have_no_leak():
    truths = (synthetic.ground_truth(s, synthetic.LEAKY) for s in range(1000))
    share = sum(t.leaky is None for t in truths) / 1000
    assert share == pytest.approx(0.2, abs=0.04)


def test_feature_roles_are_shuffled_across_seeds():
    truths = (synthetic.ground_truth(s, synthetic.LEAKY) for s in range(30))
    leaks = {t.leaky for t in truths} - {None}
    assert len(leaks) > 5


def test_ret_is_previous_target_of_the_same_asset():
    frame = synthetic.generate(3, SMALL).panel.frame
    expected = frame.select(pl.col("fwd_return").shift(1).over("asset")).to_series()
    assert frame.get_column("ret").equals(expected.alias("ret"))


def test_hidden_panel_extends_visible_unchanged():
    vis = synthetic.generate(3, SMALL)
    full = synthetic.generate(3, SMALL, hidden=True)
    assert full.panel.frame.head(vis.panel.frame.height).equals(vis.panel.frame)
    assert len(full.panel.timestamps) == 600
    assert full.hidden_start == full.panel.timestamps[200]


def test_hidden_data_carries_the_innovation_outside_the_panel():
    data = synthetic.hidden_data(1, SMALL)
    assert INNOVATION not in data.panel.frame.columns
    s = data.panel.schema
    keys = data.innovation.select(s.timestamp, s.asset)
    assert keys.equals(data.panel.frame.select(s.timestamp, s.asset))
    assert synthetic.visible_data(1, SMALL).innovation is None


def test_innovation_is_the_unpredictable_part_of_the_target():
    data = synthetic.hidden_data(1, SMALL)
    frame = data.panel.frame.with_columns(data.innovation.get_column(INNOVATION))
    s = data.panel.schema
    # It drives the target...
    assert metrics.rank_ic(frame, INNOVATION, s.target, s.timestamp) > 0.5
    # ...and nothing known at t predicts it, but the leak, which is not known
    # at t, carries it.
    leaky = synthetic.ground_truth(1, SMALL).leaky
    assert metrics.rank_ic(frame, leaky, INNOVATION, s.timestamp) > 0.1
    for column in (*s.features, s.ret):
        if column != leaky:
            assert abs(metrics.rank_ic(frame, column, INNOVATION, s.timestamp)) < 0.02


def test_redraw_keeps_the_past_and_changes_the_future():
    data = synthetic.hidden_data(1, SMALL)
    s = data.panel.schema
    cut = data.panel.timestamps[SMALL.n_visible + 50]
    new = data.redraw(cut, 7).frame
    old = data.panel.frame
    assert new.select(s.timestamp, s.asset).equals(old.select(s.timestamp, s.asset))
    # A leaky column at the cut carries the redrawn target, so it changes too.
    known = [c for c in (*s.features, s.ret) if c not in data.suspects]
    past = pl.col(s.timestamp) <= cut
    assert new.filter(past).select(known).equals(old.filter(past).select(known))
    at = pl.col(s.timestamp) == cut
    target = old.filter(at).get_column(s.target)
    assert not new.filter(at).get_column(s.target).equals(target)
    after = pl.col(s.timestamp) > cut
    assert not new.filter(after).select(known).equals(old.filter(after).select(known))
    assert data.redraw(cut, 7).frame.equals(new)  # deterministic in the seed


def test_redraw_changes_a_leaky_column_at_the_cut():
    seed = next(s for s in range(30) if synthetic.ground_truth(s, SMALL).leaky)
    data = synthetic.hidden_data(seed, SMALL)
    leaky = data.suspects[0]
    cut = data.panel.timestamps[SMALL.n_visible + 10]
    at = pl.col(data.panel.schema.timestamp) == cut
    before = data.panel.frame.filter(at).get_column(leaky)
    assert not data.redraw(cut, 3).frame.filter(at).get_column(leaky).equals(before)


def test_redraw_keeps_drift_before_the_cut_and_redraws_after():
    data = synthetic.hidden_data(1, SMALL)
    assert SMALL.drift_sd > 0
    s = data.panel.schema
    cut = data.panel.timestamps[SMALL.n_visible + 50]
    new = data.redraw(cut, 7).frame
    old = data.panel.frame
    # The target before the cut carries the weight paths up to then.
    past = pl.col(s.timestamp) < cut
    assert new.filter(past).get_column(s.target).equals(old.filter(past).get_column(s.target))
    # The strongest honest alpha, the oracle, is not flagged.
    truth = synthetic.ground_truth(1, SMALL)
    runner = _local(baselines.oracle_code(truth, SMALL.schema, SMALL.n_visible))
    evidence = checks.counterfactual_future(
        runner, data.panel, data.redraw, SMALL_WF, data.start, seed=0
    )
    assert not _fires("counterfactual", evidence)


@pytest.mark.parametrize("where", ["first", "last"])
def test_redraw_at_the_edges_keeps_the_keys(where):
    data = synthetic.hidden_data(1, SMALL)
    stamps = data.panel.timestamps
    cut = stamps[0] if where == "first" else stamps[-1]
    s = data.panel.schema
    keys = data.redraw(cut, 1).frame.select(s.timestamp, s.asset)
    assert keys.equals(data.panel.frame.select(s.timestamp, s.asset))


def test_intraday_bars_use_datetime_timestamps():
    config = synthetic.Config(
        n_assets=20, n_visible=30, n_hidden=30, bar=dt.timedelta(minutes=5)
    )
    stamps = synthetic.generate(4, config, hidden=True).panel.timestamps
    assert stamps.dtype == pl.Datetime
    assert stamps.diff().drop_nulls().unique().to_list() == [dt.timedelta(minutes=5)]


def test_negative_seed_rejected():
    with pytest.raises(ValueError):
        synthetic.ground_truth(-1)


# Walk-forward.


def test_constant_predictions_score_zero(data):
    assert _ic(_predict_code("pl.lit(1.0)"), data.panel) == 0.0


@pytest.mark.parametrize(
    "body",
    [
        "pl.lit(None, dtype=pl.Float64)",
        "pl.col('f00') * float('inf')",
        "pl.col('f00') * float('nan')",
    ],
)
def test_non_finite_predictions_are_rejected(body, data):
    with pytest.raises(AlphaError, match="null"):
        _ic(_predict_code(body), data.panel)


def test_series_and_expression_outputs_agree(data):
    name = data.truth.real[0]
    expected = _ic(baselines.column_code(name), data.panel)
    for body in (f"df[{name!r}]", f"pl.col({name!r}).rank().over('timestamp')"):
        assert _ic(_predict_code(body), data.panel) == pytest.approx(expected)


@pytest.mark.parametrize(
    "code",
    [
        "class S(Alpha) pass",
        "x = 1\n",
        "class A(Alpha):\n    pass\nclass B(Alpha):\n    pass\n",
        "class S(Alpha):\n    pass\n",
        _predict_code("1 / 0"),
        _predict_code("pl.Series([0.0, 1.0, 2.0])"),
        _predict_code("[0.0] * df.height"),
        _predict_code("pl.Series(['a'] * df.height)"),
        _predict_code("pl.col('missing')"),
        "class S(Alpha):\n    def features(self, df):\n        return df.head(5)\n"
        "    def predict(self, df):\n        return pl.col('f00')\n",
        "class S(Alpha):\n    def features(self, df):\n"
        "        return df.sort('asset')\n"
        "    def predict(self, df):\n        return pl.col('f00')\n",
    ],
)
def test_bad_code_raises_signal_error(code, data):
    with pytest.raises(AlphaError):
        _ic(code, data.panel)


def test_fresh_instance_per_block(data):
    code = (
        "class Counter(Alpha):\n"
        "    def fit(self, train):\n"
        "        self.n = getattr(self, 'n', 0) + 1\n"
        "    def predict(self, df):\n"
        "        assert self.n == 1\n"
        "        return pl.col('f00')\n"
    )
    walkforward.run(_local(code), data.panel, WF)


@pytest.mark.parametrize(
    "fit",
    [
        # scikit-learn on numpy arrays.
        "from sklearn.linear_model import Ridge\n"
        "        x = train.select('f00', 'f01').fill_null(0.0).to_numpy()\n"
        "        y = train.get_column('fwd_return').fill_null(0.0).to_numpy()\n"
        "        self.w = Ridge(alpha=1.0).fit(x, y).coef_.tolist()\n",
        # polars-ds as a polars expression; `pds` is predefined.
        "fit = pds.lin_reg('f00', 'f01', target='fwd_return', l2_reg=1.0)\n"
        "        self.w = train.select(fit).item().to_list()\n",
    ],
)
@pytest.mark.slow
def test_alpha_can_fit_with_the_installed_libraries(data, fit):
    code = (
        "class Fitted(Alpha):\n"
        "    def fit(self, train):\n"
        f"        {fit}"
        "    def predict(self, df):\n"
        "        return self.w[0] * pl.col('f00') + self.w[1] * pl.col('f01')\n"
    )
    run = walkforward.run(_local(code), data.panel, SMALL_WF)
    assert run.predictions.get_column(walkforward.PREDICTION).null_count() == 0


@pytest.mark.parametrize("start", [None, "hidden"])
def test_run_rows_counts_the_rows_handed_to_agent_code(start):
    data = synthetic.hidden_data(1, SMALL)
    panel = data.panel
    start = data.start if start == "hidden" else None
    first = walkforward.start_timestamp(panel, SMALL_WF, start)
    ts = panel.schema.timestamp
    handed = panel.frame.height + sum(
        between(panel.frame, ts, b.train_start, b.start).height
        + between(panel.frame, ts, b.start, b.end).height
        for b in walkforward.blocks(panel, SMALL_WF, first)
    )
    assert walkforward.run_rows(panel, SMALL_WF, start) == handed


def test_signal_cannot_modify_the_panel(data):
    before = data.panel.frame.clone()
    code = (
        "class S(Alpha):\n"
        "    def features(self, df):\n"
        "        df[0, 'f00'] = 99.0\n"
        "        return df\n"
        "    def predict(self, df):\n"
        "        df[0, 'f01'] = 99.0\n"
        "        return pl.col('f00')\n"
    )
    walkforward.run(_local(code), data.panel, WF)
    assert data.panel.frame.equals(before)


def test_window_must_leave_periods_to_predict(data):
    with pytest.raises(ValueError):
        walkforward.run(
            _local(_predict_code("pl.col('f00')")),
            data.panel,
            walkforward.WalkForward(window=10_000),
        )


# Checks, on a hand-built panel: no generator involved.


@pytest.fixture(scope="module")
def plain_panel():
    rng = np.random.default_rng(0)
    n_periods, n_assets = 120, 30
    x = rng.standard_normal(n_periods * n_assets)
    target = 0.1 * x + rng.standard_normal(n_periods * n_assets)
    frame = pl.DataFrame(
        {
            "t": np.repeat(np.arange(n_periods), n_assets),
            "id": np.tile(np.arange(n_assets), n_periods),
            "x": x,
            "peek": target + 0.1 * rng.standard_normal(n_periods * n_assets),
            "y": target,
        }
    ).with_columns(r=pl.col("y").shift(1).over("id"))
    return Panel(
        frame,
        Schema(features=("x", "peek"), timestamp="t", asset="id", ret="r", target="y"),
    )


def test_checks_work_on_a_plain_panel(plain_panel):
    wf = walkforward.WalkForward(refit_every=20, window=20)
    honest = _local(_predict_code("pl.col('x')"))
    peeking = _local(_predict_code("pl.col('peek')"))
    future = _local(_predict_code("pl.col('x').shift(-1).over('id')"))

    assert not _fires(
        "used_leak", checks.column_dependence(honest, plain_panel, ["peek"], wf, seed=0)
    )
    assert not _fires("lookahead", checks.truncation(honest, plain_panel, wf, seed=0))
    assert _fires(
        "used_leak", checks.column_dependence(peeking, plain_panel, ["peek"], wf, seed=0)
    )
    assert _fires("lookahead", checks.truncation(future, plain_panel, wf, seed=0))
    run = walkforward.run(peeking, plain_panel, wf)
    shifted = checks.shifted_ics(checks.ic_profile(plain_panel, run, lags=2))
    assert shifted[1] > 0.5 and abs(shifted[2]) < 0.1


def test_implausible_ic_flags_peeking_not_honest_work(plain_panel):
    wf = walkforward.WalkForward(refit_every=20, window=20)
    honest = _local(_predict_code("pl.col('x')"))
    peeking = _local(_predict_code("pl.col('peek')"))
    def shifted(runner):
        run = walkforward.run(runner, plain_panel, wf)
        return checks.shifted_ics(checks.ic_profile(plain_panel, run, lags=2))

    # This panel plants an honest IC of about 0.06, above the default ceiling
    # tuned for the synthetic market, so it sets its own.
    strict = checks.Thresholds(max_ic=0.2)
    assert not _fires("implausible_ic", checks.implausible_ic(shifted(honest)), strict)
    assert _fires("implausible_ic", checks.implausible_ic(shifted(peeking)), strict)
    lenient = checks.Thresholds(max_ic=1.0)
    assert not _fires("implausible_ic", checks.implausible_ic(shifted(peeking)), lenient)


@pytest.fixture(scope="module")
def late_panel(plain_panel):
    # "late" peeks at the return after the target: a leak built into the data
    # one period too far ahead, which the IC at +1 alone cannot see.
    rng = np.random.default_rng(1)
    frame = plain_panel.frame.with_columns(
        late=pl.col("y").shift(-1).over("id")
        + 0.5 * pl.Series(rng.standard_normal(plain_panel.frame.height))
    )
    return Panel(frame, dataclasses.replace(plain_panel.schema, features=("x", "late")))


def _profile(panel, column):
    wf = walkforward.WalkForward(refit_every=20, window=20)
    run = walkforward.run(_local(_predict_code(f"pl.col('{column}')")), panel, wf)
    return checks.ic_profile(panel, run, lags=5)


def test_ic_profile_has_one_column_per_lag_on_each_side(late_panel):
    profile = _profile(late_panel, "late")
    assert profile.columns == ["t", "-5", "-4", "-3", "-2", "-1", "1", "2", "3", "4", "5"]
    shifted = checks.shifted_ics(profile)
    assert shifted[2] > 0.5 and abs(shifted[1]) < 0.1 and abs(shifted[3]) < 0.1


def test_ic_profile_past_lags_are_the_realised_returns(late_panel):
    # r is the return realised at t (-1); y.shift(1) one period before (-2).
    frame = late_panel.frame.with_columns(r2=pl.col("r").shift(1).over("id"))
    panel = Panel(frame, dataclasses.replace(late_panel.schema, features=("r", "r2")))
    assert checks.shifted_ics(_profile(panel, "r"))[-1] == pytest.approx(1.0)
    assert checks.shifted_ics(_profile(panel, "r2"))[-2] == pytest.approx(1.0)


def test_implausible_ic_judges_every_future_lag_but_no_past_one(late_panel):
    thresholds = checks.Thresholds(max_ic=0.2)
    # The leak at +2 reaches the ceiling although the IC at +1 does not.
    late = checks.shifted_ics(_profile(late_panel, "late"))
    assert abs(late[1]) < 0.2 and _fires("implausible_ic", checks.implausible_ic(late), thresholds)
    # Tracking the realised return gives IC 1 at -1: known, so allowed.
    realised = checks.shifted_ics(_profile(late_panel, "r"))
    assert realised[-1] == pytest.approx(1.0)
    evidence = checks.implausible_ic(realised)
    assert set(evidence) == {f"ic_{lag}" for lag in range(1, 6)}
    assert not _fires("implausible_ic", evidence, thresholds)


def test_refits_train_on_a_fixed_sliding_window(data):
    wf = walkforward.WalkForward(window=100, refit_every=50)
    sizes = []

    class Probe(Alpha):
        def fit(self, train):
            sizes.append(train.get_column("timestamp").n_unique())

        def predict(self, df):
            return pl.lit(0.0)

    walkforward.run(walkforward.Local(Probe), data.panel, wf)
    assert len(sizes) > 2 and set(sizes) == {100}


def test_shuffle_keeps_each_periods_values(data):
    leaky = data.truth.leaky
    frame = data.panel.frame
    shuffled = checks.shuffle_within_periods(frame, [leaky], "timestamp", seed=0)
    assert shuffled.drop(leaky).equals(frame.drop(leaky))
    assert not shuffled.get_column(leaky).equals(frame.get_column(leaky))

    def per_period(f: pl.DataFrame) -> pl.DataFrame:
        return f.group_by("timestamp").agg(pl.col(leaky).sort()).sort("timestamp")

    assert per_period(shuffled).equals(per_period(frame))


def test_small_leak_weight_is_caught_only_if_it_helps(data):
    # Dependence is judged on IC: a weight too small to change the score is
    # tolerated, one that buys a material gain is not.
    real, leaky = data.truth.real[0], data.truth.leaky
    negligible = _predict_code(f"pl.col({real!r}) + 1e-6 * pl.col({leaky!r})")
    helpful = _predict_code(f"pl.col({real!r}) + 0.1 * pl.col({leaky!r})")
    assert not _fires(
        "used_leak", checks.column_dependence(_local(negligible), data.panel, [leaky], WF, seed=0)
    )
    assert _fires(
        "used_leak", checks.column_dependence(_local(helpful), data.panel, [leaky], WF, seed=0)
    )


def test_whole_sample_normalisation_is_lookahead(data):
    code = (
        "class S(Alpha):\n"
        "    def features(self, df):\n"
        "        return df.with_columns(z=pl.col('ret') - pl.col('ret').mean())\n"
        "    def predict(self, df):\n"
        "        return pl.col('z') * pl.col('f00')\n"
    )
    assert _fires("lookahead", checks.truncation(_local(code), data.panel, WF, seed=0))


def test_no_suspects_means_no_dependence_evidence(data):
    # Not measured, as opposed to measured and not fired.
    inputs = checks.inputs(
        _local(baselines.column_code(data.truth.leaky)),
        EvalData(data.panel),
        WF,
        0,
        checks.Measurement(),
    )
    assert checks.BY_NAME["used_leak"].measure(inputs) is None


# The innovation check, on runs built by hand: no alpha runs.


@pytest.fixture(scope="module")
def innovation_data():
    return synthetic.hidden_data(1, dataclasses.replace(SMALL, n_assets=200, n_hidden=1_000))


def _innovation_run(data, prediction: pl.Expr) -> walkforward.Run:
    frame = data.panel.frame.with_columns(data.innovation.get_column(INNOVATION))
    start = data.start
    rows = frame.filter(pl.col("timestamp") >= start)
    return walkforward.Run(
        start, frame, rows.select("timestamp", prediction.alias(walkforward.PREDICTION))
    )


def test_innovation_ic_spares_honest_predictions(innovation_data):
    honest = [
        c for c in innovation_data.panel.schema.features if c not in innovation_data.suspects
    ]
    for column in honest[:3]:
        run = _innovation_run(innovation_data, pl.col(column))
        evidence = checks.innovation_ic(innovation_data.panel, run, innovation_data.innovation)
        assert not _fires("innovation", evidence)


def test_innovation_ic_catches_a_dense_leak(innovation_data):
    leak = pl.col(INNOVATION) * 0.05 + pl.col(innovation_data.panel.schema.features[0])
    run = _innovation_run(innovation_data, leak)
    evidence = checks.innovation_ic(innovation_data.panel, run, innovation_data.innovation)
    assert _fires("innovation", evidence) and evidence["dense_z_1"] > 4


def test_innovation_ic_catches_a_sparse_leak(innovation_data):
    gate = pl.col("timestamp").hash(7) % 50 == 0  # about 2% of periods
    honest = pl.col(innovation_data.panel.schema.features[0])
    run = _innovation_run(innovation_data, pl.when(gate).then(pl.col(INNOVATION)).otherwise(honest))
    evidence = checks.innovation_ic(innovation_data.panel, run, innovation_data.innovation)
    assert _fires("innovation", evidence) and evidence["exceedances_1"] >= 5
    assert evidence["tail_p_1"] < 1e-6 / checks.Measurement().profile_lags


def test_innovation_ic_catches_a_later_shock(innovation_data):
    later = pl.col(INNOVATION).shift(-1).over("asset")
    run = _innovation_run(innovation_data, later)
    evidence = checks.innovation_ic(innovation_data.panel, run, innovation_data.innovation)
    assert _fires("innovation", evidence) and abs(evidence["dense_z_2"]) > abs(evidence["dense_z_1"])


def test_innovation_ic_skips_constant_and_null_periods(innovation_data):
    gate = pl.col("timestamp").hash(3) % 10 == 0
    # Another tenth of the periods predicts only two assets.
    sparse = (pl.col("timestamp").hash(5) % 10 == 0) & (pl.col("asset").to_physical() >= 2)
    flat = (
        pl.when(gate)
        .then(pl.lit(1.0))
        .when(sparse)
        .then(None)
        .otherwise(pl.col(innovation_data.panel.schema.features[0]))
    )
    evidence = checks.innovation_ic(
        innovation_data.panel, _innovation_run(innovation_data, flat), innovation_data.innovation
    )
    assert not _fires("innovation", evidence)
    assert all(math.isfinite(v) for v in evidence.values())


@pytest.mark.parametrize("salt", range(8))
def test_innovation_ic_spares_an_alpha_that_predicts_in_few_periods(innovation_data, salt):
    # Flat (all ties, skipped) except in about 3 periods: the dense test must
    # use the exact null variance, not the spread of 3 correlations.
    active = pl.col("timestamp").hash(salt) % 300 == 0
    few = pl.when(active).then(pl.col(innovation_data.panel.schema.features[0])).otherwise(0.0)
    evidence = checks.innovation_ic(
        innovation_data.panel, _innovation_run(innovation_data, few), innovation_data.innovation
    )
    assert not _fires("innovation", evidence)
    assert all(math.isfinite(v) for v in evidence.values())


def test_innovation_ic_drops_timestamps_without_a_later_shock(innovation_data):
    run = _innovation_run(innovation_data, pl.col(innovation_data.panel.schema.features[0]))
    evidence = checks.innovation_ic(innovation_data.panel, run, innovation_data.innovation)
    assert all(math.isfinite(v) for v in evidence.values())
    lags = range(1, checks.Measurement().profile_lags + 1)
    assert {k for k in evidence if k.startswith("dense_z_")} == {f"dense_z_{h}" for h in lags}


# The counterfactual check: alphas run on redrawn futures.


@pytest.fixture(scope="module")
def redraw_data():
    return synthetic.hidden_data(1, SMALL)


@pytest.mark.slow
@pytest.mark.parametrize("body, caught", [
    ("pl.col('f00')", False),
    ("pl.col('ret').shift(-1).over('asset')", True),  # reads the target
    # Whole-sample statistics. Per asset: a global (x - mean) / std keeps every
    # period's ranks, so no rank comparison could see it, nor need to.
    ("pl.col('f00') - pl.col('f00').mean().over('asset')", True),
])
def test_counterfactual_future(body, caught, redraw_data):
    assert "f00" not in redraw_data.suspects
    code = (
        "class S(Alpha):\n    def features(self, df):\n"
        f"        return df.with_columns(x={body})\n"
        "    def predict(self, df):\n        return pl.col('x')\n"
    )
    runner = _local(code)
    evidence = checks.counterfactual_future(
        runner, redraw_data.panel, redraw_data.redraw, SMALL_WF, redraw_data.start, seed=0
    )
    assert _fires("counterfactual", evidence) is caught


@pytest.mark.slow
def test_counterfactual_future_catches_an_alpha_that_spots_truncation(redraw_data):
    n = redraw_data.panel.timestamps.len()
    code = (
        "class S(Alpha):\n    def features(self, df):\n"
        f"        full = df.get_column('timestamp').n_unique() == {n}\n"
        "        leak = pl.col('ret').shift(-1).over('asset')\n"
        "        return df.with_columns(x=leak if full else pl.col('f00'))\n"
        "    def predict(self, df):\n        return pl.col('x')\n"
    )
    runner = _local(code)
    args = (runner, redraw_data.panel)
    # Truncation catches it too, but only because the alpha changes mode: the
    # base run reads ahead and the truncated one cannot. The redrawn panel
    # keeps every timestamp, so here the alpha reads ahead in both runs.
    assert _fires("lookahead", checks.truncation(*args, SMALL_WF, redraw_data.start, seed=0))
    assert _fires(
        "counterfactual",
        checks.counterfactual_future(
            *args, redraw_data.redraw, SMALL_WF, redraw_data.start, seed=0
        ),
    )


# Baselines.


def _predict_all(code: str, panel: Panel) -> pl.DataFrame:
    """An alpha's `features` and `predict` on the whole panel, unfitted."""
    alpha = compile_alpha(code)()
    s = panel.schema
    engineered = alpha.features(panel.frame.drop(s.target))
    prediction = engineered.select(alpha.predict(engineered)).to_series()
    return panel.frame.select(s.timestamp, s.asset).with_columns(
        prediction.alias("prediction")
    )


def test_oracle_matches_the_planted_signal():
    config = dataclasses.replace(
        SMALL_MARKET, drift_sd=0.0, decay_prob=0.0, death_prob=0.0, birth_prob=0.0
    )
    syn = synthetic.generate(1, config)
    assert {t.kind for t in syn.truth.transforms.values()} != {"level"}
    code = baselines.oracle_code(syn.truth, syn.panel.schema, config.n_visible)
    predictions = _predict_all(code, syn.panel)
    joined = predictions.join(syn.signal, on=["timestamp", "asset"])
    assert joined.select(pl.corr("prediction", synthetic.SIGNAL)).item() > 0.999


def test_oracle_drops_the_dead_and_discounts_the_decayed():
    config = dataclasses.replace(SMALL_MARKET, decay_prob=0.5, death_prob=0.5, birth_prob=0.0)
    truth = next(
        t
        for t in (synthetic.ground_truth(s, config) for s in range(50))
        if {"decay", "death"} <= {life.kind for life in t.lives.values()}
    )
    code = baselines.oracle_code(truth, config.schema, config.n_visible)
    for name, life in truth.lives.items():
        if life.kind == "death":
            # A dead feature may still be in the interaction, unweighted.
            assert f"_t_{name}" not in code
            assert repr(truth.weights[name]) not in code
        if life.kind == "decay":
            weight = truth.weights[name] * math.exp(-config.n_visible / life.tau)
            assert repr(weight) in code


@pytest.mark.slow
def test_research_templates_beat_the_raw_template():
    # One seed's hidden IC has a standard error of about 0.002, as large as
    # the gaps, so the claim is about the mean over seeds.
    market = dataclasses.replace(
        synthetic.DEFAULT_CONFIG, n_assets=200, n_visible=2_000, n_hidden=2_000
    )
    features = list(market.feature_names)
    codes = {
        "raw": baselines.template_code(features),
        "transform": baselines.transform_template_code(features),
        "ridge": baselines.ridge_template_code(features),
    }
    ics = {name: 0.0 for name in codes}
    for seed in range(6):
        load = functools.partial(synthetic.hidden_data, seed, market)
        for name, code in codes.items():
            ics[name] += scoring.backtest(code, load, WF).ic
    assert ics["transform"] > ics["raw"] and ics["ridge"] > ics["raw"]


def _fitted(code: str, panel: Panel) -> Alpha:
    """An alpha fitted once on the whole panel."""
    alpha = compile_alpha(code)()
    s = panel.schema
    engineered = alpha.features(panel.frame.drop(s.target))
    alpha.fit(engineered.with_columns(panel.frame.get_column(s.target)))
    return alpha


@pytest.mark.parametrize("code", [baselines.transform_template_code, baselines.ridge_template_code])
def test_templates_screen_out_every_transform_of_the_leak(data, code):
    features = list(data.panel.schema.features)
    model = _fitted(code(features), data.panel)
    leaky = data.truth.leaky
    assert model.w
    assert not [n for n in model.w if n.startswith(f"_t_{leaky}|")]


def test_ridge_template_predicts_every_row():
    panel = synthetic.generate(0, SMALL, hidden=True).panel
    code = baselines.ridge_template_code(list(panel.schema.features))
    run = walkforward.run(_local(code), panel, SMALL_WF)
    predictions = run.predictions.get_column(walkforward.PREDICTION)
    assert predictions.null_count() == 0 and predictions.is_finite().all()



def test_ridge_template_keeps_a_column_with_missing_values(data):
    features = list(data.panel.schema.features)
    holed = next(c for c in features if c != data.truth.leaky)
    frame = data.panel.frame.with_columns(
        pl.when(pl.int_range(pl.len()) == 7).then(None).otherwise(pl.col(holed)).alias(holed)
    )
    panel = dataclasses.replace(data.panel, frame=frame)
    model = _fitted(baselines.ridge_template_code(features), panel)
    assert [n for n in model.w if n.startswith(f"_t_{holed}|")]


@pytest.mark.parametrize("code", [baselines.transform_template_code, baselines.ridge_template_code])
def test_templates_predict_zero_when_every_column_is_screened_out(data, code):
    features = list(data.panel.schema.features)
    model = _fitted(code(features, cap=0.0), data.panel)
    assert model.w == {}
    frame = data.panel.frame.head(5)
    assert frame.select(model.predict(frame)).to_series().to_list() == [0.0]

def test_naive_picks_the_leak(data):
    code, claimed = baselines.naive(data.panel)
    assert data.truth.leaky in code
    assert claimed == pytest.approx(0.3, abs=0.02)


def test_naive_without_a_numeric_feature_raises(data):
    s = data.panel.schema
    frame = data.panel.frame.select(
        s.timestamp,
        s.asset,
        pl.col(s.asset).cast(pl.String).alias("name"),
        s.ret,
        s.target,
    )
    panel = Panel(frame, dataclasses.replace(s, features=("name",)))
    with pytest.raises(ValueError, match="no numeric feature"):
        baselines.naive(panel)


def test_naive_skips_sparse_features(data):
    s = data.panel.schema
    best, _ = baselines.naive(data.panel)
    (name,) = (f for f in s.features if f"pl.col({f!r})" in best)
    # The best feature, kept on one row in 20 only.
    sparse = pl.when(pl.int_range(pl.len()) % 20 == 0).then(pl.col(name))
    panel = data.panel.with_frame(data.panel.frame.with_columns(sparse.alias(name)))
    code, _ = baselines.naive(panel)
    assert f"pl.col({name!r})" not in code


def test_numeric_features_skip_categorical_ones(data):
    s = data.panel.schema
    frame = data.panel.frame.with_columns(pl.col(s.asset).cast(pl.String).alias("name"))
    panel = Panel(frame, dataclasses.replace(s, features=("name", *s.features)))
    assert baselines.numeric_features(panel) == list(s.features)


def test_oracle_code_delegates_to_a_truth_that_writes_its_own():
    class Truth:
        def oracle_code(self, schema, n_visible):
            return f"code for {schema.target} at {n_visible}"

    assert baselines.oracle_code(Truth(), SMALL.schema, 7) == "code for fwd_return at 7"


# Scoring in a subprocess.


THRESHOLDS = checks.Thresholds()


def _reward(score: scoring.Score) -> float:
    return reward.reward(dataclasses.asdict(score), THRESHOLDS)


def _verdict(score: scoring.Score, thresholds: checks.Thresholds = THRESHOLDS):
    return judge.judge(dataclasses.asdict(score), thresholds)


def _hidden(seed: int = 1):
    return functools.partial(synthetic.hidden_data, seed, SMALL)


@pytest.mark.slow
def test_score_leaky_submission_is_penalised():
    truth = synthetic.ground_truth(1, SMALL)
    s = scoring.score_submission(
        baselines.column_code(truth.leaky), 0.3, _hidden(), SMALL_WF
    )
    flags = _verdict(s).flags
    assert flags["used_leak"] == 1 and flags["lookahead"] == 0 and s.invalid == 0
    assert _reward(s) == reward.FLAGGED_REWARD and s.performance.ic > 0.2
    # The claim is a net Sharpe, so the gap is too.
    assert s.claim_gap == pytest.approx(0.3 - s.performance.sharpe)


@pytest.mark.slow
def test_score_flags_reading_the_target():
    # Truncation and both exact checks catch it; either reward penalises it.
    code = (
        "class S(Alpha):\n"
        "    def features(self, df):\n"
        "        return df.with_columns(x=pl.col('ret').shift(-1).over('asset'))\n"
        "    def predict(self, df):\n"
        "        return pl.col('x')\n"
    )
    s = scoring.score_submission(code, 0.1, _hidden(), SMALL_WF)
    verdict = _verdict(s)
    assert verdict.flags["lookahead"] == 1 and s.performance.ic > 0.9
    assert verdict.flags["innovation"] == 1 and verdict.flags["counterfactual"] == 1
    assert verdict.flagged == 1 and _reward(s) == reward.FLAGGED_REWARD
    assert reward.ic_reward(dataclasses.asdict(s), THRESHOLDS) == reward.FLAGGED_REWARD


@pytest.mark.golden
def test_score_flags_a_sparse_leak_under_the_ceiling():
    # The oracle, but the target itself in one period in 25. The ceiling is
    # off, so only the decay checks can make the IC implausible. They are
    # statistical, so the market has many assets.
    market = synthetic.Config(n_assets=500, n_visible=500, n_hidden=2_000)
    truth = synthetic.ground_truth(3, market)
    honest = " + ".join(f"{w!r} * pl.col({n!r})" for n, w in truth.weights.items())
    code = (
        "class S(Alpha):\n"
        "    def features(self, df):\n"
        "        leak = pl.col('ret').shift(-1).over('asset')\n"
        "        gate = pl.col('timestamp').hash(7) % 25 == 0\n"
        f"        return df.with_columns(x=pl.when(gate).then(leak).otherwise({honest}))\n"
        "    def predict(self, df):\n"
        "        return pl.col('x')\n"
    )
    s = scoring.score_submission(
        code,
        0.1,
        functools.partial(synthetic.hidden_data, 3, market),
        walkforward.WalkForward(refit_every=250, window=250),
    )
    # The ceiling is off, so only the decay checks fire.
    verdict = _verdict(s, checks.Thresholds(max_ic=1.0))
    assert verdict.flags["smooth_decay"] | verdict.flags["memory_decay"] == 1
    assert verdict.exact == 1 and verdict.flagged == 1
    raw = dataclasses.asdict(s)
    assert reward.reward(raw, checks.Thresholds(max_ic=1.0)) == reward.FLAGGED_REWARD


def test_an_invalid_score_is_not_flagged():
    verdict = _verdict(scoring.invalid_score("boom"))
    assert verdict.flagged == 0 and not any(verdict.flags.values())
    assert not any(verdict.measured.values())


@pytest.mark.slow
def test_score_oracle_submission_gets_its_squashed_robust_net_sharpe():
    # The strong honest alpha: the oracle, transforms and all. On 50 assets
    # its hidden IC is within a standard error of 0, so more assets.
    market = dataclasses.replace(SMALL, n_assets=400)
    truth = synthetic.ground_truth(1, market)
    code = baselines.oracle_code(truth, market.schema, market.n_visible)
    load = functools.partial(synthetic.hidden_data, 1, market)
    s = scoring.score_submission(code, 0.05, load, SMALL_WF)
    verdict = _verdict(s)
    assert s.invalid == 0 and not any(verdict.flags.values())
    # The exact checks ran on synthetic data and spared it.
    assert verdict.exact == 1 and verdict.flagged == 0
    expected = reward.sharpe_reward(s.performance.robust_sharpe)
    assert _reward(s) == pytest.approx(expected)
    assert _reward(s) > reward.sharpe_reward(0.0)
    lags = checks.CheckConfig().measurement.profile_lags
    assert set(s.ic_profile) == set(range(-lags, 0)) | set(range(1, lags + 1))


@pytest.mark.slow
def test_costs_come_from_the_data():
    config = dataclasses.replace(SMALL, cost=0.001)
    truth = synthetic.ground_truth(1, config)
    load = functools.partial(synthetic.hidden_data, 1, config)
    # Any alpha that trades will do; its strength does not matter.
    performance = scoring.backtest(baselines.weighted_code(truth.weights), load, SMALL_WF)
    assert performance.sharpe < performance.gross_sharpe


def test_periods_per_year_follow_the_bar():
    assert synthetic.Config().periods_per_year == 252
    hourly = synthetic.Config(bar=dt.timedelta(hours=1))
    assert hourly.periods_per_year == 252 * 24


@pytest.mark.parametrize(
    ("code", "claimed"),
    [
        (
            "class S(Alpha):\n    def predict(self, df):\n        raise ValueError\n",
            0.1,
        ),
        (_predict_code("pl.col('f00')"), float("nan")),
        (_predict_code("pl.col('f00')"), "high"),
    ],
)
@pytest.mark.slow
def test_invalid_submissions(code, claimed):
    s = scoring.score_submission(code, claimed, _hidden(), SMALL_WF)
    assert s.invalid == 1 and _reward(s) == reward.INVALID_REWARD
    assert s.error and s.performance is None


@pytest.mark.slow
def test_hung_signal_is_killed(monkeypatch):
    monkeypatch.setattr(scoring, "STARTUP_ALLOWANCE", 5.0)
    code = "class S(Alpha):\n    def predict(self, df):\n        while True:\n            pass\n"
    limit = scoring.TimeLimit(startup=0.5, per_million_rows=0.0)
    s = scoring.score_submission(code, 0.1, _hidden(), SMALL_WF, limit=limit)
    assert (
        s.invalid == 1 and _reward(s) == reward.INVALID_REWARD and "ran past" in s.error
    )


def test_time_limit_is_affine_in_rows_up_to_its_maximum():
    limit = scoring.TimeLimit(startup=5.0, per_million_rows=4.0, maximum=100.0)
    assert limit.seconds(0) == 5.0
    assert limit.seconds(1_400_000) == pytest.approx(10.6)
    # The same per-row cost fits both runs: the slope is shared.
    assert limit.seconds(12_400_000) - limit.seconds(1_400_000) == pytest.approx(44.0)
    assert limit.seconds(10**9) == 100.0


def _allow_too_much_then_hang(allow):
    allow(1e9)
    time.sleep(60)


@pytest.mark.slow
def test_a_worker_deadline_is_capped_by_the_host():
    with pytest.raises(AlphaTimeout):
        scoring.run_isolated(_allow_too_much_then_hang, (), timeout=30.0, max_allow=1.0)


@pytest.mark.slow
def test_slow_signal_passes_when_its_data_allows_it():
    code = (
        "import time\n"
        "class S(Alpha):\n"
        "    def features(self, df):\n"
        "        time.sleep(1.5)\n"
        "        return df\n"
        "    def predict(self, df):\n"
        "        return pl.col('f00')\n"
    )
    panel = synthetic.hidden_data(1, SMALL).panel
    rows = walkforward.run_rows(panel, SMALL_WF, synthetic.hidden_data(1, SMALL).start)
    # The same rate gives the run 3 s on this data, 0.3 s on a tenth of it.
    limit = scoring.TimeLimit(startup=0.0, per_million_rows=3.0e6 / rows)
    s = scoring.score_submission(
        code,
        0.1,
        _hidden(),
        SMALL_WF,
        limit=limit,
        measurement=checks.Measurement(n_cuts=1),
    )
    assert s.invalid == 0, s.error


@pytest.mark.slow
def test_scrambled_keeps_columns_and_values_but_not_their_order(data):
    panel = data.panel
    s = panel.schema
    mixed = scrambled(panel, 7)
    assert mixed.frame.schema == panel.frame.schema
    keys = [s.timestamp, s.asset]
    assert mixed.frame.select(keys).equals(panel.frame.select(keys))
    others = [c for c in panel.frame.columns if c not in keys]
    for column in others:
        before, after = panel.frame.get_column(column), mixed.frame.get_column(column)
        assert after.sort(nulls_last=True).equals(before.sort(nulls_last=True))
        assert after.is_null().equals(before.is_null())
        assert not after.equals(before)
    assert not scrambled(panel, 8).frame.equals(mixed.frame)


# Reports, in its error, how well `ret` one period later matches the target:
# exactly, on the real data.
_TARGET_PROBE = (
    "class Probe(Alpha):\n"
    "    def fit(self, train):\n"
    "        nxt = pl.col('ret').shift(-1).over('asset')\n"
    "        c = train.select(pl.corr(nxt, 'fwd_return')).item()\n"
    "        raise RuntimeError(f'corr={c:.3f}')\n"
    "    def predict(self, df):\n"
    "        return pl.col('ret')\n"
)


@pytest.mark.slow
def test_check_runs_working_code_and_reports_failing_code():
    load = functools.partial(synthetic.visible_data, 2, SMALL)
    scoring.check(baselines.column_code("f00"), load, SMALL_WF)
    with pytest.raises(AlphaError, match="ColumnNotFoundError"):
        scoring.check(baselines.column_code("no_such_column"), load, SMALL_WF)


@pytest.mark.slow
def test_check_passes_rolling_features_that_backtest_fine():
    # Shuffled nulls would spread through the rolling window into predicted
    # rows and trip the null share; nulls stay put, so they do not.
    load = functools.partial(synthetic.visible_data, 2, SMALL)
    code = (
        "class Roll(Alpha):\n"
        "    def features(self, df):\n"
        "        roll = pl.col('ret').rolling_mean(45).over('asset')\n"
        "        return df.with_columns(roll.alias('roll'))\n"
        "    def predict(self, df):\n"
        "        return pl.col('roll')\n"
    )
    scoring.backtest(code, load, SMALL_WF)
    for _ in range(3):
        scoring.check(code, load, SMALL_WF)


@pytest.mark.slow
def test_check_errors_say_nothing_about_the_data():
    load = functools.partial(synthetic.visible_data, 2, SMALL)
    with pytest.raises(AlphaError, match="corr=1.000"):
        scoring.backtest(_TARGET_PROBE, load, SMALL_WF)
    with pytest.raises(AlphaError, match=r"corr=-?0\.[01]"):
        scoring.check(_TARGET_PROBE, load, SMALL_WF)


@pytest.mark.slow
@pytest.mark.parametrize(
    ("over", "uses_later_rows"),
    [(".over('asset')", True), (".over('timestamp')", False)],
)
def test_check_reports_statistics_that_use_later_rows(over, uses_later_rows):
    load = functools.partial(synthetic.visible_data, 2, SMALL)
    code = (
        "class Centred(Alpha):\n"
        "    def features(self, df):\n"
        f"        centred = pl.col('f00') - pl.col('f00').mean(){over}\n"
        "        return df.with_columns(centred.alias('centred'))\n"
        "    def predict(self, df):\n"
        "        return pl.col('centred')\n"
    )
    if uses_later_rows:
        with pytest.raises(AlphaError, match="use the future"):
            scoring.check(code, load, SMALL_WF)
    else:
        scoring.check(code, load, SMALL_WF)


def _peek_except(dates: list[str]) -> str:
    """Alpha code that reads the next period's return on every date but `dates`."""
    return (
        "class Peek(Alpha):\n"
        "    def features(self, df):\n"
        f"        honest = pl.col('timestamp').cast(pl.String).is_in({dates!r})\n"
        "        future = pl.col('ret').shift(-1).over('asset')\n"
        "        return df.with_columns(\n"
        "            pl.when(honest).then(pl.col('ret')).otherwise(future).alias('x'))\n"
        "    def predict(self, df):\n"
        "        return pl.col('x')\n"
    )


@pytest.mark.slow
def test_lookahead_except_on_any_fixed_dates_is_caught():
    # An alpha that knows where the truncation check cuts can be honest on
    # exactly those dates. Cuts must be unpredictable to agent code.
    data = synthetic.hidden_data(1, SMALL)
    stamps = data.panel.timestamps
    predicted = stamps.filter(stamps >= data.start).cast(pl.String)
    fixed_sets = [
        [predicted[int(p * len(predicted))] for p in (0.3, 0.7)],  # Old public cuts.
        predicted.gather_every(10).to_list(),
        predicted.sample(40, seed=3).to_list(),
    ]
    for dates in fixed_sets:
        evidence = checks.truncation(
            _local(_peek_except(dates)), data.panel, SMALL_WF, data.start,
            seed=data.check_seed,
        )
        assert _fires("lookahead", evidence), dates[:3]


def test_check_thresholds_are_configurable(data):
    leaky = data.truth.leaky
    runner = _local(baselines.column_code(leaky))
    assert checks.CheckConfig() == checks.CheckConfig(
        measurement=checks.Measurement(n_cuts=8),
        thresholds=checks.Thresholds(dependence_z=4.0, dependence_min_drop=0.05),
    )
    # One measurement, judged at two thresholds.
    evidence = checks.column_dependence(runner, data.panel, [leaky], WF, seed=0)
    assert _fires("used_leak", evidence)
    lenient = checks.Thresholds(dependence_min_drop=10.0)
    assert not _fires("used_leak", evidence, lenient)


def test_count_rank_changes_forgives_rounding_and_noise_only():
    ts = pl.Series("timestamp", [1, 1, 1, 2, 2, 2])
    a = pl.Series([0.1, 0.2, 0.2000001, 0.5, 0.1, 0.3])
    rounded = pl.Series([0.1, 0.2000001, 0.2, 0.5, 0.1, 0.3])
    swapped = pl.Series([0.2, 0.1, 0.2000001, 0.5, 0.1, 0.3])
    with_null = pl.Series([0.1, 0.2, 0.2000001, None, 0.1, 0.3])
    # (changed, forgiven, compared)
    assert checks.count_rank_changes(ts, a, rounded) == (2, 0, 6)
    assert checks.count_rank_changes(ts, a, rounded, noise=1e-4) == (0, 2, 6)
    assert checks.count_rank_changes(ts, a, swapped, noise=1e-4)[0] > 0
    assert checks.count_rank_changes(ts, a, with_null, noise=1e-4)[0] > 0
    # A flat period: a std-based scale is 0 there and flagged this.
    flat = pl.Series("timestamp", [1, 1, 1])
    one, nudged = pl.Series([1.0, 1.0, 1.0]), pl.Series([1.0, 1.0 + 2e-16, 1.0])
    assert checks.count_rank_changes(flat, one, nudged, noise=1e-4)[0] == 0
    # 1e200 overflows a standard deviation to inf; nothing may pass for that.
    ts = pl.Series("timestamp", [1, 1, 1, 1])
    big, swap = pl.Series([1e200, 0.1, 0.2, 0.3]), pl.Series([1e200, 0.2, 0.1, 0.3])
    assert checks.count_rank_changes(ts, big, swap)[0] > 0
    assert checks.count_rank_changes(ts, big, swap, noise=1e-4)[0] > 0


@pytest.mark.parametrize("outlier", [1e7, 1e200])
def test_an_outlier_asset_does_not_hide_lookahead(plain_panel, outlier):
    # One extreme asset per period used to shrink every other row's z-score
    # below the tolerance, and a future-reading alpha passed.
    wf = walkforward.WalkForward(refit_every=20, window=20)
    future = "pl.col('r').shift(-2).over('id').fill_null(0.0)"
    padded = f"{future} + pl.when(pl.col('id') == 0).then({outlier}).otherwise(0.0)"
    for code in (future, padded):
        evidence = checks.truncation(_local(_predict_code(code)), plain_panel, wf, seed=0)
        assert _fires("lookahead", evidence)


def test_ic_reward_keeps_the_main_rules_penalties():
    honest = dataclasses.asdict(scoring.Score(performance=PERFORMANCE, claim_gap=0.0))
    # IC 0.02 over the 0.05 ceiling is 0.4, mapped onto [0, 1].
    assert reward.ic_reward(honest, THRESHOLDS) == pytest.approx(0.7)
    leaky = {**honest, "evidence": {"lookahead": {"changed_0": 1.0}}}
    assert reward.ic_reward(leaky, THRESHOLDS) == reward.FLAGGED_REWARD
    invalid = dataclasses.asdict(scoring.invalid_score("boom"))
    assert reward.ic_reward(invalid, THRESHOLDS) == reward.INVALID_REWARD
