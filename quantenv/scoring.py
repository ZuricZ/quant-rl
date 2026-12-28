"""Backtests and final scores, run in a separate process with time limits.

Generic over the data: the caller passes a loader, a picklable callable that
returns a panel.EvalData. The worker process calls it, so the data, hidden periods
included, exists only inside that process. The worker is trusted: it runs the
walk-forward and the checks, and runs the agent's code only through
`quantenv.sandbox`, one fresh child process per pipeline run.
"""

import dataclasses
import math
import multiprocessing as mp
import secrets
import time
from collections.abc import Callable
from typing import Any

from quantenv import analysis, checks, metrics, walkforward
from quantenv.alpha import AlphaError, AlphaTimeout
from quantenv.panel import EvalData, between, scrambled
from quantenv.sandbox import Sandbox, SandboxError
from quantenv.walkforward import PREDICTION, Run, WalkForward

# Allowance for process start-up and loading the data, and again on top of
# the alpha's runs, after which a hung worker is killed.
STARTUP_ALLOWANCE = 60.0

type Loader = Callable[[], EvalData]
# What a worker calls to set its own deadline, in seconds from now.
type Allow = Callable[[float], None]

# What a worker reports: a new deadline, a result, the alpha's failure, or the
# scoring's own.
_ALLOW, _OK, _ALPHA_ERROR, _SCORING_ERROR = "allow", "ok", "alpha", "scoring"


@dataclasses.dataclass(frozen=True)
class TimeLimit:
    """Wall-clock limit of one pipeline run, scaled with the data.

    The limit is `startup` plus `per_million_rows` for every million rows
    the run hands to agent code (`walkforward.run_rows`), up to `maximum`.
    Being affine, it keeps one promise below the maximum: an alpha that fits
    its backtest limit and costs the same per row, and the same to start,
    also fits the scored run's. See the spec, Decision 21, for the
    measurements behind the defaults.

    Attributes:
        startup: Seconds for start-up, which does not scale with the data.
        per_million_rows: Seconds per million rows.
        maximum: Ceiling in seconds. It also bounds the deadline a scoring
            worker may set for itself, which the host checks.
    """

    startup: float = 5.0
    per_million_rows: float = 4.0
    maximum: float = 600.0

    def seconds(self, rows: int) -> float:
        """The limit of one pipeline run.

        Args:
            rows: Rows the run hands to agent code.

        Returns:
            The limit in seconds.
        """
        return min(self.maximum, self.startup + self.per_million_rows * rows / 1e6)


# The version of `Score`'s format; scores from before it have no `schema` key
# and are read by `judge.judge` from their stored flags.
SCHEMA = 2


@dataclasses.dataclass(frozen=True, kw_only=True)
class Score:
    """Raw outcome of scoring one submission: measurements, no verdicts. The
    host judges the evidence (`quantenv.judge.judge`) and turns it into a
    reward (`quantenv.reward`).

    Attributes:
        schema: The format's version, `SCHEMA`.
        invalid: 1 if the code errored, timed out or the claim was not a
            finite number, else 0.
        error: Why the submission was invalid, or "".
        performance: The walk-forward portfolio on the scored periods; None
            if invalid.
        claim_gap: Claimed minus realised net Sharpe; NaN if invalid.
        ic_profile: Mean rank IC at each lag of the IC profile (see
            `checks.ic_profile`): -1 is the return realised at t, 1 the
            target. Empty if invalid.
        style_ics: Mean rank IC of the predictions against each style's
            reference signal (`checks.style_ics`). Empty if invalid.
        reference_ics: Mean rank IC of the predictions against each of the
            data's reference signals (`checks.reference_ics`). Empty if
            invalid or the data has none.
        evidence: The evidence of every check that could measure, by check
            name (`checks.CHECKS`); a check that could not run is absent.
    """

    schema: int = SCHEMA
    invalid: int = 0
    error: str = ""
    performance: metrics.Performance | None
    claim_gap: float
    ic_profile: dict[int, float] = dataclasses.field(default_factory=dict)
    style_ics: dict[str, float] = dataclasses.field(default_factory=dict)
    reference_ics: dict[str, float] = dataclasses.field(default_factory=dict)
    evidence: dict[str, checks.Evidence] = dataclasses.field(default_factory=dict)


def invalid_score(error: str) -> Score:
    """The score of a submission that cannot be evaluated."""
    return Score(invalid=1, error=error, performance=None, claim_gap=float("nan"))


def backtest(
    code: str,
    load: Loader,
    wf: WalkForward = WalkForward(),
    limit: TimeLimit = TimeLimit(),
    user: str | None = None,
) -> metrics.Performance:
    """Walk-forward performance of alpha code.

    Args:
        code: Alpha code.
        load: Picklable callable returning the data.
        wf: Walk-forward settings.
        limit: Time limit of the pipeline run.
        user: Run the alpha as this dedicated user; see `Sandbox`.

    Returns:
        The performance over the predicted periods.

    Raises:
        AlphaError: If the code fails or runs past the limit.
        SandboxError: If the backtest itself fails, e.g. the sandbox user
            is unusable.
    """
    return run_isolated(
        _backtest_worker,
        (_Pipeline(code, user, limit, STARTUP_ALLOWANCE), load, wf),
        STARTUP_ALLOWANCE,
        max_allow=limit.maximum + STARTUP_ALLOWANCE,
    )


# Cuts of `check`, each one more pipeline run at most. Lookahead through a
# statistic over all dates changes predictions at almost any cut.
CHECK_CUTS = 4

LATER_ROWS = (
    "the code ran, but its predictions change when later rows are removed, so "
    "they use the future. Look for a rank, mean or other statistic taken over "
    'all timestamps at once: `x.over("timestamp").mean()` is one, '
    '`x.mean().over("timestamp")` is not'
)


def check(
    code: str,
    load: Loader,
    wf: WalkForward = WalkForward(),
    limit: TimeLimit = TimeLimit(),
    user: str | None = None,
) -> None:
    """Runs alpha code walk-forward, as `backtest` does, on scrambled data.

    The data is `load()`'s with every column but the keys shuffled across
    rows on its own (`panel.scrambled`), with a fresh seed that agent code
    never sees, so a run tests that the code works on data of this shape,
    columns and size, within the same time limit, but nothing it computes,
    nor any error it raises, says anything about the data's signal.

    The same scrambled data is then cut at `CHECK_CUTS` random timestamps and
    rerun (`checks.truncation`): a prediction that changes when later rows are
    removed was made with them.

    Args:
        code: Alpha code.
        load: Picklable callable returning the data.
        wf: Walk-forward settings.
        limit: Time limit of each pipeline run.
        user: Run the alpha as this dedicated user; see `Sandbox`.

    Raises:
        AlphaError: If the code fails, runs past the limit or uses later
            rows.
        SandboxError: If the run itself fails, e.g. the sandbox user is
            unusable.
    """
    run_isolated(
        _check_worker,
        (_Pipeline(code, user, limit, STARTUP_ALLOWANCE), load, wf),
        STARTUP_ALLOWANCE,
        max_allow=limit.maximum + STARTUP_ALLOWANCE,
    )


def analyze(
    code: str,
    columns: list[str],
    load: Loader,
    limit: TimeLimit = TimeLimit(),
    user: str | None = None,
) -> analysis.Analysis:
    """Diagnostics of columns that alpha code's `features` makes.

    Only `features` runs, once, on the observable columns, exactly as in a
    walk-forward run; the target is joined to its output afterwards, outside
    agent code, and `analysis.analyze` reports on the columns.

    Args:
        code: Alpha code.
        columns: Columns of the `features` output to analyse.
        load: Picklable callable returning the data.
        limit: Time limit of the run, for the rows `features` gets.
        user: Run the alpha as this dedicated user; see `Sandbox`.

    Returns:
        The analysis.

    Raises:
        AlphaError: If the code fails or runs past the limit, or the columns
            cannot be analysed (`analysis.validate_columns`).
        SandboxError: If the run itself fails, e.g. the sandbox user is
            unusable.
    """
    return run_isolated(
        _analyze_worker,
        (code, list(columns), load, limit, user),
        STARTUP_ALLOWANCE,
        max_allow=limit.maximum + STARTUP_ALLOWANCE,
    )


def score_submission(
    code: str,
    claimed_sharpe: Any,
    load: Loader,
    wf: WalkForward = WalkForward(),
    limit: TimeLimit = TimeLimit(),
    user: str | None = None,
    measurement: checks.Measurement = checks.Measurement(),
) -> Score:
    """Scores a submission and runs every check.

    Args:
        code: Alpha code.
        claimed_sharpe: The net Sharpe the agent expects on unseen data.
        load: Picklable callable returning the data.
        wf: Walk-forward settings.
        limit: Time limit of each pipeline run; each check adds runs. All
            runs get the limit of the full one, the largest.
        user: Run the alpha as this dedicated user; see `Sandbox`.
        measurement: Settings of what the checks measure. Thresholds are
            the host's (`quantenv.judge`); the grader never sees them.

    Returns:
        The score. Never raises for bad code.

    Raises:
        SandboxError: If scoring itself fails, e.g. the sandbox user is
            unusable. The submission is not to blame, so it is not scored.
    """
    try:
        claimed = float(claimed_sharpe)
    except (TypeError, ValueError):
        return invalid_score(f"claimed Sharpe is not a number: {claimed_sharpe!r}")
    if not math.isfinite(claimed):
        return invalid_score(f"claimed Sharpe is not finite: {claimed}")
    try:
        return run_isolated(
            _score_worker,
            (
                _Pipeline(code, user, limit, STARTUP_ALLOWANCE),
                load,
                wf,
                measurement,
                claimed,
            ),
            STARTUP_ALLOWANCE,
            # Pipeline runs at most: base, column dependence, one per
            # truncation cut and one per counterfactual cut.
            max_allow=max_runs(measurement) * limit.maximum + STARTUP_ALLOWANCE,
        )
    except AlphaError as e:
        return invalid_score(str(e))


def max_runs(measurement: checks.Measurement) -> int:
    """The most pipeline runs scoring one submission makes, on any data.

    Args:
        measurement: Settings of the checks; uses `n_cuts` and
            `counterfactual_cuts`.

    Returns:
        The base run, the column dependence run, one per truncation cut and
        one per counterfactual cut.
    """
    return 2 + measurement.n_cuts + measurement.counterfactual_cuts


def run_isolated[*Ts, R](
    target: Callable[[Allow, *Ts], R],
    args: tuple[*Ts],
    timeout: float,
    max_allow: float = float("inf"),
) -> R:
    """Runs a function in a fresh process and returns its result.

    The process is killed if it runs past its deadline: `timeout` seconds
    after the start, or what the target set. `target` is called as
    `target(allow, *args)`; `allow(seconds)` moves the deadline to that many
    seconds from now, at most `max_allow`, for a target that only learns how
    long it needs once it has loaded its data. It may be called once.
    `target` must be a module-level function so that it can be pickled.

    Args:
        target: Function to call.
        args: Positional arguments after `allow`, all picklable.
        timeout: Wall-clock limit in seconds until the target calls `allow`.
        max_allow: Most seconds `allow` may grant; larger requests are cut
            to it.

    Returns:
        Whatever `target` returns.

    Raises:
        AlphaTimeout: If the process runs past its deadline.
        AlphaError: If `target` raises AlphaError, or the process dies.
        SandboxError: If `target` raises anything else: a problem with the
            scoring itself, not with the alpha. Also if `allow` arrives
            twice, which only a forged message can do.
    """
    ctx = mp.get_context("spawn")
    parent, child = ctx.Pipe(duplex=False)
    proc = ctx.Process(target=_child, args=(child, target, args), daemon=True)
    proc.start()
    child.close()
    started = time.monotonic()
    deadline = started + timeout
    allowed = False
    try:
        while True:
            if not parent.poll(max(deadline - time.monotonic(), 0.0)):
                raise AlphaTimeout(f"ran past {deadline - started:.0f} s")
            kind, payload = parent.recv()
            if kind != _ALLOW:
                break
            if allowed:
                raise SandboxError("scoring worker set its deadline twice")
            allowed = True
            deadline = time.monotonic() + min(float(payload), max_allow)
    except EOFError as e:
        raise AlphaError("worker process died") from e
    finally:
        if proc.is_alive():
            proc.kill()
        proc.join()
        parent.close()
    if kind == _ALPHA_ERROR:
        raise AlphaError(payload)
    if kind == _SCORING_ERROR:
        raise SandboxError(payload)
    return payload


def _child[*Ts](conn, target: Callable[[Allow, *Ts], object], args: tuple[*Ts]) -> None:
    def allow(seconds: float) -> None:
        conn.send((_ALLOW, seconds))

    try:
        result = (_OK, target(allow, *args))
    except AlphaError as e:
        result = (_ALPHA_ERROR, str(e))
    except Exception as e:
        result = (_SCORING_ERROR, f"{type(e).__name__}: {e}")
    conn.send(result)
    conn.close()


def _performance(data: EvalData, run: Run) -> metrics.Performance:
    s = data.panel.schema
    frame = between(
        data.panel.frame.select(s.timestamp, s.asset, s.target), s.timestamp, run.start
    )
    return metrics.performance(
        frame.with_columns(run.predictions.get_column(PREDICTION)),
        PREDICTION,
        s.target,
        s.timestamp,
        s.asset,
        cost=data.cost,
        periods_per_year=data.periods_per_year,
    )


@dataclasses.dataclass(frozen=True)
class _Pipeline:
    """What a worker needs to build its sandbox once the data is loaded."""

    code: str
    user: str | None
    limit: TimeLimit
    # Deadline slack on top of the runs, for checks and metrics.
    slack: float

    def sandbox(
        self, allow: Allow, data: EvalData, wf: WalkForward, runs: int
    ) -> Sandbox:
        """A sandbox for runs on `data`, and the worker's deadline.

        Args:
            allow: Sets the worker's deadline (see `run_isolated`).
            data: The loaded data.
            wf: Walk-forward settings.
            runs: Pipeline runs the worker will make.

        Returns:
            A sandbox whose per-session limit fits a full run on `data`, the
            largest; the deadline allows `runs` of them plus `slack`.
        """
        seconds = self.limit.seconds(walkforward.run_rows(data.panel, wf, data.start))
        allow(runs * seconds + self.slack)
        return Sandbox(self.code, seconds, self.user)


def _backtest_worker(
    allow: Allow, pipeline: _Pipeline, load: Loader, wf: WalkForward
) -> metrics.Performance:
    data = load()
    sandbox = pipeline.sandbox(allow, data, wf, runs=1)
    run = walkforward.run(sandbox, data.panel, wf, data.start)
    return _performance(data, run)


def _check_worker(
    allow: Allow, pipeline: _Pipeline, load: Loader, wf: WalkForward
) -> None:
    data = load()
    sandbox = pipeline.sandbox(allow, data, wf, runs=1 + CHECK_CUTS)
    panel = scrambled(data.panel, secrets.randbits(64))
    run = walkforward.run(sandbox, panel, wf, data.start)
    evidence = checks.truncation(
        sandbox,
        panel,
        wf,
        data.start,
        run,
        seed=secrets.randbits(63),
        measurement=checks.Measurement(n_cuts=CHECK_CUTS),
    )
    if any(n for key, n in evidence.items() if key.startswith("changed_")):
        raise AlphaError(LATER_ROWS)


def _analyze_worker(
    allow: Allow,
    code: str,
    columns: list[str],
    load: Loader,
    limit: TimeLimit,
    user: str | None,
) -> analysis.Analysis:
    data = load()
    panel = data.panel
    s = panel.schema
    # The limit of a full run, as a backtest gets, so that any `features`
    # that fits a backtest also fits an analysis.
    seconds = limit.seconds(walkforward.run_rows(panel, WalkForward(), data.start))
    allow(seconds + STARTUP_ALLOWANCE)
    with Sandbox(code, seconds, user).session(s.timestamp) as session:
        engineered = walkforward.engineer(session, panel)
    try:
        analysis.validate_columns(engineered, columns, {s.timestamp, s.asset, s.target})
    except ValueError as e:
        raise AlphaError(str(e)) from None
    return analysis.analyze(panel, engineered, columns, data.periods_per_year)


def _score_worker(
    allow: Allow,
    pipeline: _Pipeline,
    load: Loader,
    wf: WalkForward,
    measurement: checks.Measurement,
    claimed: float,
) -> Score:
    """Runs the alpha and every check the data supports, and measures them.

    Every check measures and none judges: the evidence goes into the score
    and the host applies the thresholds. A check that compares several
    reruns stops at its first change. The innovation and the redraw stay in
    this trusted process: only the panels the checks build reach the sandbox.
    """
    data = load()
    # Pipeline runs: base, column dependence if there are suspects, one per
    # truncation cut, and one per counterfactual cut if the data can redraw.
    runs = (
        1
        + bool(data.suspects)
        + measurement.n_cuts
        + measurement.counterfactual_cuts * (data.redraw is not None)
    )
    sandbox = pipeline.sandbox(allow, data, wf, runs=runs)
    return score_data(sandbox, data, wf, measurement, claimed)


def score_data(
    runner: walkforward.Runner,
    data: EvalData,
    wf: WalkForward,
    measurement: checks.Measurement,
    claimed: float,
) -> Score:
    """Runs the alpha on the scoring data and measures every check.

    What the grader's worker does once it has loaded the data and built its
    runner; also for scripts that grade in process.

    Args:
        runner: Runs the alpha.
        data: The scoring data.
        wf: Walk-forward settings.
        measurement: Settings of what the checks measure.
        claimed: The net Sharpe the agent expects on unseen data.

    Returns:
        The score.

    Raises:
        AlphaError: If the base run fails.
    """
    seed = data.check_seed if data.check_seed is not None else secrets.randbits(64)
    inputs = checks.inputs(runner, data, wf, seed, measurement)
    # Every check runs, so a score holds all the evidence there is.
    measured = {check.name: check.measure(inputs) for check in checks.CHECKS}
    performance = _performance(data, inputs.base)
    return Score(
        performance=performance,
        claim_gap=claimed - performance.sharpe,
        ic_profile=checks.shifted_ics(inputs.profile),
        style_ics=checks.style_ics(data.panel, inputs.base),
        reference_ics=checks.reference_ics(data.panel, inputs.base, data.references),
        evidence={name: ev for name, ev in measured.items() if ev is not None},
    )
