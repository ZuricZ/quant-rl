"""The default generator's market looks like one: each mechanism is visible
in the data. `PLAIN` turns them all off."""

import collections
import dataclasses
import datetime as dt
import math

import polars as pl
import pytest
from conftest import SMALL_MARKET

from quantenv import metrics
from quantenv.sources import synthetic

SEED = 11


@pytest.fixture(scope="module")
def frame() -> pl.DataFrame:
    return synthetic.generate(SEED).panel.frame


def _features() -> list[str]:
    return synthetic.DEFAULT_CONFIG.feature_names


def test_features_share_common_factors(frame):
    corr = frame.select(_features()).corr()
    off_diagonal = [
        abs(corr[i, j]) for i in range(len(corr)) for j in range(len(corr)) if i != j
    ]
    assert max(off_diagonal) > 0.2


def test_features_persist_over_time(frame):
    # The leak is built from next-period returns, so it does not persist.
    leaky = synthetic.ground_truth(SEED).leaky
    lag = frame.select(
        pl.corr(pl.col(f), pl.col(f).shift(1).over("asset"))
        for f in _features()
        if f != leaky
    ).row(0)
    assert min(lag) > 0.5


def test_returns_move_together(frame):
    # With independent assets the cross-sectional mean would have 1/200 of
    # an asset's variance.
    market = frame.group_by("timestamp").agg(pl.col("fwd_return").mean())
    ratio = market["fwd_return"].var() / frame["fwd_return"].var()
    assert ratio > 0.03


def test_returns_have_fat_tails_and_clustered_volatility(frame):
    assert frame["fwd_return"].kurtosis() > 1.0
    size = (
        frame.group_by("timestamp", maintain_order=True)
        .agg(pl.col("fwd_return").abs().mean().alias("size"))
        .select(pl.corr("size", pl.col("size").shift(1)))
        .item()
    )
    assert size > 0.2


def test_signal_has_an_interaction_of_two_real_features():
    truth = synthetic.ground_truth(SEED)
    assert truth.interaction is not None
    assert set(truth.interaction) <= set(truth.real)
    assert truth.interaction_weight > 0


def test_visible_panel_is_a_prefix_of_the_full_one():
    frame = synthetic.generate(SEED, SMALL_MARKET).panel.frame
    full = synthetic.generate(SEED, SMALL_MARKET, hidden=True).panel.frame
    full = full.head(frame.height)
    # Equal up to float summation order in per-period standardisation.
    numeric = [c for c in frame.columns if c not in ("timestamp", "asset")]
    assert full.select("timestamp", "asset").equals(frame.select("timestamp", "asset"))
    diff = (full.select(numeric) - frame.select(numeric)).select(pl.all().abs().max())
    assert max(v for v in diff.row(0) if v is not None) < 1e-12


def test_default_cost_is_positive_and_plain_is_frictionless():
    assert synthetic.DEFAULT_CONFIG.cost > 0
    assert synthetic.PLAIN.cost == 0


def test_plain_features_are_independent_draws():
    frame = synthetic.generate(SEED, synthetic.PLAIN).panel.frame
    lag = frame.select(
        pl.corr(pl.col(f), pl.col(f).shift(1).over("asset")) for f in _features()
    ).row(0)
    assert max(abs(v) for v in lag) < 0.02


def test_return_scale_and_start_date_are_configurable():
    base = synthetic.generate(SEED, synthetic.PLAIN).panel.frame
    config = dataclasses.replace(
        synthetic.PLAIN, return_vol=0.04, start=dt.datetime(2010, 1, 4)
    )
    scaled = synthetic.generate(SEED, config).panel.frame
    ratio = scaled["fwd_return"].std() / base["fwd_return"].std()
    assert ratio == pytest.approx(2.0)
    assert scaled["timestamp"].min() == dt.date(2010, 1, 4)


def _eval_markets(n: int = 30) -> list[synthetic.Config]:
    return [synthetic.task_config(synthetic.variation_seed(i, "eval", 0)) for i in range(n)]


def test_eval_variation_is_fixed_whatever_the_secret_and_balanced():
    a = [synthetic.variation_seed(i, "eval", 1) for i in range(30)]
    b = [synthetic.variation_seed(i, "eval", 2) for i in range(30)]
    assert a == b
    styles = [m.style for m in _eval_markets()]
    assert styles == [synthetic.STYLES[i % 5] for i in range(30)]


def test_train_variation_follows_the_seed_without_revealing_it():
    assert synthetic.variation_seed(0, "train", 5) != synthetic.variation_seed(0, "train", 6)
    assert synthetic.variation_seed(0, "train", 5) != 5


def test_variation_changes_shape_names_start_and_cost():
    markets = _eval_markets()
    assert len({m.n_assets for m in markets}) > 1
    assert len({m.n_visible for m in markets}) > 1
    assert len({m.n_features for m in markets}) > 1
    assert len({m.feature_names[0] for m in markets}) > 1
    assert len({m.start for m in markets}) > 1
    assert len({m.cost for m in markets}) > 1
    assert synthetic.task_config(None) == synthetic.DEFAULT_CONFIG
    for m in markets:
        assert len(m.feature_names) == m.n_features
        assert not {"timestamp", "asset", "ret", "fwd_return"} & set(m.feature_names)
        # Daily bars, planted ICs as in the default market, a business-day start.
        assert m.bar is None and m.real_ic_range == synthetic.DEFAULT_CONFIG.real_ic_range
        assert m.start.weekday() < 5


def test_low_turnover_tasks_pay_more_to_trade():
    for m in _eval_markets():
        if m.style == "low_turnover":
            assert m.cost >= 3e-4
        else:
            assert m.cost <= 3e-4


@pytest.mark.parametrize("style", ["momentum", "reversal"])
def test_past_return_signal_is_planted_in_ret(style):
    config = dataclasses.replace(
        synthetic.PLAIN,
        style=style,
        ret_signal_ic=0.04 if style == "momentum" else -0.04,
        ret_signal_horizon=5,
        n_visible=3_000,
    )
    syn = synthetic.generate(SEED, config)
    frame = syn.panel.frame.with_columns(
        pl.col("ret").rolling_sum(5).over("asset").alias("past")
    )
    ic = metrics.rank_ic(frame, "past", "fwd_return", "timestamp")
    assert ic == pytest.approx(config.ret_signal_ic, abs=0.01)
    assert syn.truth.ret_signal[0] == 5


def test_past_return_signal_keeps_the_visible_panel_a_prefix():
    market = next(m for m in _eval_markets() if m.style == "momentum")
    market = dataclasses.replace(
        market,
        n_assets=SMALL_MARKET.n_assets,
        n_visible=SMALL_MARKET.n_visible,
        n_hidden=SMALL_MARKET.n_hidden,
    )
    visible = synthetic.generate(SEED, market).panel.frame
    full = synthetic.generate(SEED, market, hidden=True).panel.frame.head(visible.height)
    numeric = [c for c in visible.columns if c not in ("timestamp", "asset")]
    diff = (full.select(numeric) - visible.select(numeric)).select(pl.all().abs().max())
    assert max(v for v in diff.row(0) if v is not None) < 1e-12


def test_config_rejects_bad_names_and_styles():
    with pytest.raises(ValueError, match="names"):
        dataclasses.replace(synthetic.DEFAULT_CONFIG, names=("a", "a"))
    with pytest.raises(ValueError, match="style"):
        dataclasses.replace(synthetic.DEFAULT_CONFIG, style="carry")


def test_plain_features_are_level_and_steady():
    truth = synthetic.ground_truth(SEED, synthetic.PLAIN)
    assert truth.transforms and truth.lives
    assert all(t.kind == "level" for t in truth.transforms.values())
    assert all(life.kind == "steady" for life in truth.lives.values())


def test_transform_and_life_draws_follow_the_mix():
    kinds, lives = collections.Counter(), collections.Counter()
    for seed in range(400):
        truth = synthetic.ground_truth(seed)
        kinds.update(t.kind for t in truth.transforms.values())
        lives.update(life.kind for life in truth.lives.values())
    total = sum(kinds.values())
    assert kinds["change"] / total == pytest.approx(0.30, abs=0.05)
    assert kinds["extremes"] / total == pytest.approx(0.15, abs=0.04)
    assert lives["decay"] / total == pytest.approx(0.40, abs=0.05)
    assert lives["death"] / total == pytest.approx(0.15, abs=0.04)


def test_conditional_uses_a_noise_column_and_falls_back_without_one():
    for seed in range(200):
        truth = synthetic.ground_truth(seed)
        for t in truth.transforms.values():
            if t.kind == "conditional":
                assert t.other in truth.noise
    crowded = dataclasses.replace(
        synthetic.DEFAULT_CONFIG,
        n_features=5,
        n_real=4,
        transform_mix=(("conditional", 1.0),),
    )
    truth = synthetic.ground_truth(SEED, crowded)  # No noise column left.
    assert not truth.noise
    assert all(t.kind == "change" for t in truth.transforms.values())


def test_life_events_land_inside_the_visible_period():
    n = SMALL_MARKET.n_visible
    for seed in range(100):
        truth = synthetic.ground_truth(seed, SMALL_MARKET)
        for life in truth.lives.values():
            if life.kind in ("death", "birth"):
                assert 0.5 * n <= life.at <= 0.9 * n
            if life.kind == "decay":
                assert 0.4 <= 1 - math.exp(-n / life.tau) <= 0.6


def test_transforms_work_on_intraday_bars():
    config = dataclasses.replace(SMALL_MARKET, bar=dt.timedelta(minutes=5))
    syn = synthetic.generate(SEED, config)
    assert {t.kind for t in syn.truth.transforms.values()} != {"level"}
    frame = syn.panel.frame
    assert frame["fwd_return"].null_count() == 0
    assert frame["fwd_return"].is_finite().all()


def _ic_split(syn: synthetic.Synthetic, name: str, at: int) -> tuple[float, float]:
    """Mean rank IC of a real feature's transformed column before and after
    period `at`, counted from the first period."""
    frame = syn.panel.frame
    s = syn.panel.schema
    term = synthetic.transformed(name, syn.truth.transforms[name], s.asset)
    stamps = syn.panel.timestamps
    scored = frame.with_columns(term.alias("_term"))
    before = scored.filter(pl.col(s.timestamp) < stamps[at])
    after = scored.filter(pl.col(s.timestamp) >= stamps[at])
    return tuple(
        metrics.rank_ic(part, "_term", s.target, s.timestamp) for part in (before, after)
    )


def test_dead_features_stop_and_born_features_start():
    config = dataclasses.replace(
        synthetic.PLAIN, n_assets=400, n_visible=3_000, death_prob=0.5, birth_prob=0.5
    )
    seed = next(
        s
        for s in range(50)
        if {"death", "birth"}
        <= {life.kind for life in synthetic.ground_truth(s, config).lives.values()}
    )
    syn = synthetic.generate(seed, config, hidden=True)
    for name, life in syn.truth.lives.items():
        before, after = _ic_split(syn, name, life.at)
        planted = syn.truth.planted_ic[name]
        if life.kind == "death":
            assert before > 0.5 * planted and abs(after) < 0.004
        if life.kind == "birth":
            assert abs(before) < 0.004 and after > 0.5 * planted


def test_decaying_features_weaken_inside_the_visible_period():
    config = dataclasses.replace(
        synthetic.PLAIN, n_assets=400, n_visible=3_000, decay_prob=1.0
    )
    syn = synthetic.generate(SEED, config)
    assert {life.kind for life in syn.truth.lives.values()} == {"decay"}
    for name in syn.truth.real:
        first, _ = _ic_split(syn, name, 1_000)
        _, last = _ic_split(syn, name, 2_000)
        assert first > last


def test_drift_moves_weights_but_plain_has_none():
    steady = dataclasses.replace(
        synthetic.DEFAULT_CONFIG, decay_prob=0.0, death_prob=0.0, birth_prob=0.0
    )
    paths = synthetic.generate(SEED, steady, hidden=True).paths
    drift = paths.drop("timestamp").unpivot().get_column("value")
    assert drift.mean() == pytest.approx(1.0, abs=0.1)
    assert drift.std() == pytest.approx(steady.drift_sd, rel=0.3)
    plain = synthetic.generate(SEED, synthetic.PLAIN, hidden=True).paths
    assert (plain.drop("timestamp").unpivot().get_column("value") == 1.0).all()


def test_paths_follow_each_life():
    config = dataclasses.replace(SMALL_MARKET, drift_sd=0.0)
    for seed in range(20):
        syn = synthetic.generate(seed, config)
        for name, life in syn.truth.lives.items():
            path = syn.paths.get_column(name)
            if life.kind == "death":
                assert (path.head(life.at) == 1.0).all() and (path.tail(-life.at) == 0.0).all()
            if life.kind == "birth":
                assert (path.head(life.at) == 0.0).all() and (path.tail(-life.at) == 1.0).all()
            if life.kind == "decay":
                t = config.n_visible - 1
                assert path[-1] == pytest.approx(math.exp(-t / life.tau))


def test_noise_variance_must_stay_positive():
    config = dataclasses.replace(synthetic.DEFAULT_CONFIG, real_ic_range=(0.5, 0.5))
    with pytest.raises(ValueError, match="signal variance"):
        synthetic.generate(SEED, config)


def test_noise_variance_is_checked_on_the_realised_weight_paths():
    # The base signal variance leaves room for noise, but a wide drift takes
    # weights far past twice their base, so some periods' signal would not.
    config = dataclasses.replace(
        SMALL_MARKET, real_ic_range=(0.15, 0.15), drift_sd=3.0, n_hidden=0
    )
    with pytest.raises(ValueError, match="signal variance"):
        synthetic.generate(SEED, config)


@pytest.mark.parametrize(
    "field",
    [
        {"decay_loss": (0.5, 1.0)},
        {"decay_loss": (0.6, 0.4)},
        {"event_range": (0.5, 1.2)},
        {"change_windows": (0, 5)},
        {"deviation_windows": ()},
    ],
)
def test_config_rejects_bad_life_and_window_ranges(field):
    with pytest.raises(ValueError):
        dataclasses.replace(synthetic.REALISTIC, **field)


@pytest.mark.parametrize(
    "life",
    [
        synthetic.Life("steady"),
        synthetic.Life("decay", tau=50.0),
        synthetic.Life("death", at=7),
        synthetic.Life("birth", at=7),
    ],
)
def test_life_multiplier_matches_the_weight_path(life):
    config = dataclasses.replace(synthetic.REALISTIC, drift_sd=0.0)
    frame = pl.DataFrame({config.schema.timestamp: range(20)}).with_columns(
        pl.int_range(pl.len()).alias(synthetic._PERIOD)
    )
    path = frame.with_columns(
        synthetic.weight_path("f", life, config).alias("m")
    ).get_column("m")
    assert path.to_list() == pytest.approx([life.multiplier(t) for t in range(20)])


@pytest.mark.parametrize(
    "transform",
    [
        synthetic.Transform("level"),
        synthetic.Transform("change", window=3, scale=1.5),
        synthetic.Transform("deviation", window=4, scale=0.7),
        synthetic.Transform("change", window=3, scale=1.5, warmup=(1.0, 0.8, 1.2)),
        synthetic.Transform("deviation", window=4, scale=0.7, warmup=(1.0, 0.6, 0.9)),
        synthetic.Transform("conditional", other="g", center=0.2, scale=1.1),
        synthetic.Transform("extremes", sign=-1.0, center=0.8, scale=0.6),
    ],
)
def test_transform_code_matches_the_transformed_column(transform):
    frame = pl.DataFrame(
        {
            "asset": ["a", "b"] * 10,
            "f": [float(i * i % 7) - 3.0 for i in range(20)],
            "g": [float(i % 5) - 2.0 for i in range(20)],
        }
    )
    expected = frame.select(synthetic.transformed("f", transform, "asset"))
    actual = frame.select(eval(transform.code("f", "asset")))
    assert actual.to_series().to_list() == expected.to_series().to_list()
