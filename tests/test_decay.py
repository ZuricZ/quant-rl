"""The IC decay checks: block bootstrap, smooth decay (B), memory decay (C)."""

import numpy as np
import polars as pl
import pytest

from quantenv import checks, walkforward
from quantenv.alpha import compile_alpha
from quantenv.panel import Panel, Schema


def test_bootstrap_rows_are_moving_blocks():
    draws = checks.bootstrap_rows(100, block=20, draws=5, seed=0)
    assert len(draws) == 5 and all(d.len() == 100 for d in draws)
    for d in draws:
        first = d.slice(0, 20)
        assert (first.diff().drop_nulls() == 1).all()
        assert d.min() >= 0 and d.max() <= 99


def test_bootstrap_rows_are_seeded():
    a = checks.bootstrap_rows(100, 20, 3, seed=1)
    again = checks.bootstrap_rows(100, 20, 3, seed=1)
    other = checks.bootstrap_rows(100, 20, 3, seed=2)
    assert all(x.equals(y) for x, y in zip(a, again))
    assert not all(x.equals(y) for x, y in zip(a, other))


def test_bootstrap_rows_differ_between_draws():
    a, b = checks.bootstrap_rows(100, 20, 2, seed=0)
    assert not a.equals(b)


def test_bootstrap_rows_handle_fewer_rows_than_a_block():
    draws = checks.bootstrap_rows(7, block=20, draws=2, seed=0)
    assert all(d.len() == 7 and d.max() <= 6 for d in draws)


def test_profile_lags_below_three_are_rejected():
    with pytest.raises(ValueError):
        checks.Measurement(profile_lags=2)


# A hand-built market: no generator involved.
N_PERIODS, N_ASSETS = 1500, 100
WF = walkforward.WalkForward(refit_every=250, window=250)


@pytest.fixture(scope="module")
def decay_panel():
    rng = np.random.default_rng(0)
    shape = (N_PERIODS, N_ASSETS)
    slow = np.empty(shape)
    slow[0] = rng.standard_normal(N_ASSETS)
    shocks = rng.standard_normal(shape) * np.sqrt(1 - 0.9**2)
    for t in range(1, N_PERIODS):
        slow[t] = 0.9 * slow[t - 1] + shocks[t]
    fast = rng.standard_normal(shape)
    # Honest ICs of about 0.02, as on the synthetic market.
    y = 0.02 * slow + 0.02 * fast + rng.standard_normal(shape)
    frame = pl.DataFrame(
        {
            "t": np.repeat(np.arange(N_PERIODS), N_ASSETS),
            "id": np.tile(np.arange(N_ASSETS), N_PERIODS),
            "slow": slow.ravel(),
            "fast": fast.ravel(),
            "noise_only": rng.standard_normal(N_PERIODS * N_ASSETS),
            "y": y.ravel(),
        }
    ).with_columns(
        r=pl.col("y").shift(1).over("id"),
        # The slow signal, but the target itself in one period in 25.
        leak=pl.when(pl.col("t") % 25 == 0).then(pl.col("y")).otherwise(pl.col("slow")),
    )
    return Panel(
        frame,
        Schema(
            features=("slow", "fast", "noise_only", "leak"),
            timestamp="t",
            asset="id",
            ret="r",
            target="y",
        ),
    )


def _run(panel, column):
    code = f"class S(Alpha):\n    def predict(self, df):\n        return pl.col({column!r})\n"
    return walkforward.run(walkforward.Local(compile_alpha(code)), panel, WF)


def _profile(panel, column):
    return checks.ic_profile(panel, _run(panel, column), 10)


def test_ic_profile_computes_only_the_lags_asked_for(decay_panel):
    run = _run(decay_panel, "leak")
    full = checks.ic_profile(decay_panel, run, 10)
    some = checks.ic_profile(decay_panel, run, 10, only=(1, 2, 5, -1))
    assert some.columns == [full.columns[0], "-1", "1", "2", "5"]
    assert some.equals(full.select(some.columns))


def _flipped(panel):
    return panel.with_frame(panel.frame.with_columns(leak=-pl.col("leak")))


def _ragged(panel):
    # About one prediction in 13 is null (under the 10% walk-forward allows),
    # in a different place each period.
    return panel.with_frame(
        panel.frame.with_columns(
            slow=pl.when(pl.col("id") % 13 == pl.col("t") % 13)
            .then(None)
            .otherwise(pl.col("slow"))
        )
    )


def _smooth(profile, thresholds=checks.Thresholds()) -> bool:
    """Whether `smooth_decay` fires on the profile; False if it cannot run."""
    evidence = checks.smooth_decay(profile, seed=0)
    return evidence is not None and checks.BY_NAME["smooth_decay"].fires(evidence, thresholds)


def _memory(delays, thresholds=checks.Thresholds()) -> bool:
    """Whether `memory_decay` fires on the delays; False if it cannot run."""
    evidence = checks.memory_decay(delays, seed=0)
    return evidence is not None and checks.BY_NAME["memory_decay"].fires(evidence, thresholds)


def test_smooth_decay_flags_a_sparse_leak(decay_panel):
    assert _smooth(_profile(decay_panel, "leak"))


def test_smooth_decay_flags_a_sign_flipped_leak(decay_panel):
    assert _smooth(_profile(_flipped(decay_panel), "leak"))


@pytest.mark.parametrize("column", ["slow", "fast", "noise_only"])
def test_smooth_decay_spares_honest_and_useless_signals(decay_panel, column):
    assert not _smooth(_profile(decay_panel, column))


def test_smooth_decay_needs_tail_significance_and_size(decay_panel):
    leak = _profile(decay_panel, "leak")
    # One measurement, judged at thresholds that each rule it out.
    for thresholds in (
        checks.Thresholds(tail_z=1e6),
        checks.Thresholds(decay_z=1e6),
        checks.Thresholds(decay_share=2.0),
    ):
        assert not _smooth(leak, thresholds)


def test_smooth_decay_runs_on_ragged_predictions(decay_panel):
    assert not _smooth(_profile(_ragged(decay_panel), "slow"))


def test_smooth_decay_reports_its_evidence_per_lag(decay_panel):
    evidence = checks.smooth_decay(_profile(decay_panel, "leak"), seed=0)
    lags = range(1, checks.Measurement().profile_lags + 1)
    assert set(evidence) == {f"{name}_{h}" for name in ("z", "share", "fit_z") for h in lags}
    # The leak is at lag 1: it stands above the others' fit.
    t = checks.Thresholds()
    assert evidence["z_1"] > t.decay_z and evidence["share_1"] >= t.decay_share
    assert evidence["fit_z_1"] > t.tail_z
    assert checks.BY_NAME["smooth_decay"].summary(evidence) == max(
        evidence[f"z_{h}"] for h in lags
    )


def _delays(panel, column):
    return checks.delay_profile(panel, _run(panel, column), 10)


def test_delay_profile_has_ics_and_memory_per_delay(decay_panel):
    d = _delays(decay_panel, "slow")
    assert d.columns == [
        "t",
        *(f"ic{k}" for k in range(11)),
        *(f"rho{k}" for k in range(1, 11)),
    ]
    assert d.select(pl.col("rho1").mean()).item() == pytest.approx(0.9, abs=0.05)
    # Rows start once a prediction 10 periods back exists.
    assert d.select(pl.col("ic10").null_count()).item() == 0


def test_memory_decay_flags_a_sparse_leak(decay_panel):
    assert _memory(_delays(decay_panel, "leak"))


def test_memory_decay_flags_a_sign_flipped_leak(decay_panel):
    assert _memory(_delays(_flipped(decay_panel), "leak"))


@pytest.mark.parametrize("column", ["slow", "fast", "noise_only"])
def test_memory_decay_spares_honest_and_useless_signals(decay_panel, column):
    assert not _memory(_delays(decay_panel, column))


def test_memory_decay_needs_significance_and_size(decay_panel):
    leak = _delays(decay_panel, "leak")
    for thresholds in (checks.Thresholds(memory_z=1e6), checks.Thresholds(decay_share=2.0)):
        assert not _memory(leak, thresholds)


def test_memory_decay_runs_on_ragged_predictions(decay_panel):
    assert not _memory(_delays(_ragged(decay_panel), "slow"))


def test_memory_decay_reports_its_evidence_per_delay(decay_panel):
    evidence = checks.memory_decay(_delays(decay_panel, "leak"), seed=0)
    delays = range(1, checks.Measurement().profile_lags + 1)
    assert set(evidence) == {f"{name}_{d}" for name in ("z", "share") for d in delays}
    t = checks.Thresholds()
    assert evidence["z_1"] > t.memory_z and evidence["share_1"] >= t.decay_share


@pytest.mark.parametrize("n", [0, 1, 20, 50, 199])
def test_too_few_periods_never_flag_nor_crash(decay_panel, n):
    # With few periods the moving-block bootstrap has too few distinct
    # blocks to estimate a standard error; the checks say nothing.
    leak_profile = _profile(decay_panel, "leak").head(n)
    leak_delays = _delays(decay_panel, "leak").head(n)
    assert checks.smooth_decay(leak_profile, seed=0) is None
    assert checks.memory_decay(leak_delays, seed=0) is None


def test_enough_periods_are_judged(decay_panel):
    m = checks.Measurement()
    n = m.decay_min_blocks * m.bootstrap_block
    assert _memory(_delays(decay_panel, "leak").head(n + 300))


def test_null_targets_are_skipped(decay_panel):
    # A target missing for some assets in some periods, e.g. a delisting.
    holes = decay_panel.with_frame(
        decay_panel.frame.with_columns(
            y=pl.when(pl.col("id") % 11 == pl.col("t") % 11)
            .then(None)
            .otherwise(pl.col("y"))
        )
    )
    assert not _smooth(_profile(holes, "slow"))
    assert not _memory(_delays(holes, "slow"))
    assert _memory(_delays(holes, "leak"))


def test_a_profile_with_one_nonzero_lag_is_judged_without_crashing(decay_panel):
    # IC exactly 0 at every lag but the target, e.g. a signal that ranks the
    # assets apart in a single period: the other lags have no log to fit.
    profile = _profile(decay_panel, "leak").with_columns(
        pl.col(c).mul(0.0) for c in _profile(decay_panel, "leak").columns[1:] if int(c) > 1
    )
    assert not _smooth(profile)


def test_style_ics_score_an_alpha_against_each_styles_reference():
    from quantenv.sources import synthetic

    data = synthetic.visible_data(0, synthetic.Config(n_assets=50, n_visible=600))
    wf = walkforward.WalkForward(refit_every=50, window=250)
    code = (
        "class S(Alpha):\n"
        "    def features(self, df):\n"
        "        return df.with_columns(r=-pl.col('ret').rolling_sum(3).over('asset'))\n"
        "    def predict(self, df):\n"
        "        return pl.col('r')\n"
    )
    run = walkforward.run(walkforward.Local(compile_alpha(code)), data.panel, wf, data.start)
    ics = checks.style_ics(data.panel, run)
    # The alpha is the reversal reference: an IC of 1 also proves the
    # predictions are aligned with the panel rows.
    assert ics["reversal"] == pytest.approx(1.0)
    assert ics["momentum"] < 0.5


@pytest.mark.parametrize("sign", [1, -1])
def test_style_ics_sign_follows_the_alphas_direction(sign):
    """A 20-period momentum alpha, built apart from the 60-period
    reference, scores positive on momentum; flipped, it scores negative."""
    from quantenv.sources import synthetic

    data = synthetic.visible_data(0, synthetic.Config(n_assets=50, n_visible=600))
    wf = walkforward.WalkForward(refit_every=50, window=250)
    code = (
        "class S(Alpha):\n"
        "    def features(self, df):\n"
        f"        r = {sign} * pl.col('ret').rolling_sum(20).over('asset')\n"
        "        return df.with_columns(r=r)\n"
        "    def predict(self, df):\n"
        "        return pl.col('r')\n"
    )
    run = walkforward.run(walkforward.Local(compile_alpha(code)), data.panel, wf, data.start)
    ics = checks.style_ics(data.panel, run, {"momentum": 60})
    assert set(ics) == {"momentum"}
    assert sign * ics["momentum"] > 0.3


def test_reference_ics_score_the_predictions_against_each_reference():
    from quantenv.sources import synthetic

    data = synthetic.visible_data(0, synthetic.Config(n_assets=50, n_visible=600))
    wf = walkforward.WalkForward(refit_every=50, window=250)
    code = (
        "class S(Alpha):\n"
        "    def features(self, df):\n"
        "        return df.with_columns(r=pl.col('ret').rolling_sum(5).over('asset'))\n"
        "    def predict(self, df):\n"
        "        return pl.col('r')\n"
    )
    run = walkforward.run(walkforward.Local(compile_alpha(code)), data.panel, wf, data.start)
    same = data.panel.frame.select(
        pl.col("ret").rolling_sum(5).over("asset").alias("same")
    ).with_columns(opposed=-pl.col("same"))
    ics = checks.reference_ics(data.panel, run, same)
    assert ics["same"] == pytest.approx(1.0)
    assert ics["opposed"] == pytest.approx(-1.0)
    assert checks.reference_ics(data.panel, run, None) == {}
