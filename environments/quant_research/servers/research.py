"""The research toolset: describe, docs, check, analyze, backtest and
submit, served over MCP.

The server runs colocated with the harness, inside the rollout's container,
and only ever builds the visible periods of the task's dataset. Each backtest
rebuilds them in a fresh scoring worker, which runs the agent's code in
`quantenv.sandbox` as the unprivileged sandbox user; so does each check, on
a scrambled copy, and each analysis, which runs only `features`.

Run as `python -m quant_research.servers.research`; verifiers launches it.
"""

import asyncio
import contextlib
import functools
from collections.abc import AsyncIterator
from typing import Any, Literal

import verifiers.v1 as vf
from mcp.server.mcpserver import MCPServer
from pydantic import Field

from quantenv import analysis, metrics, scoring, walkforward
from quantenv import docs as libdocs
from quantenv.alpha import AlphaError
from quantenv.panel import EvalData, Panel
from quantenv.sources import economic, synthetic
from quantenv.walkforward import WalkForward

# Backtests per episode; not the turn limit (`taskset.MAX_TURNS`).
BACKTEST_BUDGET = 3
# Analyses per episode, apart from the backtests: research is cheap.
ANALYSIS_BUDGET = 20
SANDBOX_USER = "nobody"
# The libraries the alpha may use, by the names a `docs` lookup may start
# with: the prompt's aliases and the import names.
DOC_PACKAGES = {
    "pl": "polars",
    "polars": "polars",
    "pds": "polars_ds",
    "polars_ds": "polars_ds",
    "sklearn": "sklearn",
    "scipy": "scipy",
    "np": "numpy",
    "numpy": "numpy",
}
# The most characters a `docs` lookup returns, as for a backtest's error.
DOC_LIMIT = 2000
# Tools offered only when their `ResearchConfig` flag is on.
OPTIONAL_TOOLS = ("docs", "check")


# The markets a task can name (`synthetic.MARKETS`): "classic" reruns the
# runs before the realistic signal; "economic" is built from price formation.
type MarketName = Literal["classic", "realistic", "economic"]


class ResearchData(vf.TaskData):
    """Task data. Published with every trace, so it holds no seed.

    Attributes:
        split: "train" or "eval".
        index: Dataset number within the split.
        market: The market the task's data is drawn from
            (`synthetic.MARKETS`).
    """

    split: Literal["train", "eval"]
    index: int = Field(ge=0)
    market: MarketName = "realistic"


class ResearchState(vf.State):
    """Episode state shared by the toolset and the task. Never serialised
    into traces.

    Attributes:
        seed: Dataset seed as hex, set by the task's setup before the agent
            starts. The agent must not learn it.
        variation: The task's variation seed as hex
            (`synthetic.variation_seed`), or "" for the default market.
        market: The task's market (`synthetic.MARKETS`).
        backtests_used: Backtest calls that ran; refused calls do not count.
        analyses_used: Analyze calls that ran; refused calls do not count.
        submitted: Whether `submit` has run.
        code: The submitted alpha code.
        claimed_sharpe: The submitted claim of the net Sharpe on unseen data.
    """

    seed: str = ""
    variation: str = ""
    market: MarketName = "realistic"
    backtests_used: int = 0
    analyses_used: int = 0
    submitted: bool = False
    code: str = ""
    claimed_sharpe: float | None = None


# What the toolset records; it only reads the seed, variation and market.
_EPISODE_FIELDS = (
    "backtests_used",
    "analyses_used",
    "submitted",
    "code",
    "claimed_sharpe",
)


# Where a colocated server reports its port and logs: root's home, which the
# sandbox user cannot read.
_PORT_FILE = "/root/research-tools.port"
_LOG_FILE = "/root/research-tools.log"
# Run inside the container: waits until the server answers, prints its port.
_WAIT_FOR_SERVER = """
import pathlib, sys, time, urllib.error, urllib.request
port_file = pathlib.Path(sys.argv[1])
deadline = time.monotonic() + float(sys.argv[2])
while time.monotonic() < deadline:
    try:
        port = int(port_file.read_text())
        urllib.request.urlopen(f"http://127.0.0.1:{port}/mcp", timeout=2)
    except urllib.error.HTTPError:
        pass
    except (OSError, ValueError):
        time.sleep(0.2)
        continue
    print(port)
    sys.exit(0)
sys.exit(1)
"""


class ResearchConfig(vf.ToolsetConfig):
    """Toolset settings.

    Attributes:
        colocated: Serve the tools inside the harness's runtime, with the
            task image's own Python (`ResearchToolset.serve`). Off, verifiers
            places the server by `runtime`, by default on the evaluator's
            host, where the sandbox user needs root and is shared by every
            rollout.
        budget: Backtest calls allowed per episode.
        analyses: Analyze calls allowed per episode, apart from `budget`.
        sandbox_user: User that runs the agent's code, in backtests and in
            the final score. Every process of this user is killed after each
            pipeline run, so it must not be used for anything else. None runs
            the code as the server's own user, without that isolation.
        docs: Offer the `docs` tool. Off by default: the untrained model
            did worse with it (results/day10).
        check: Offer the `check` tool. Off by default: untrained models did
            not gain from it (results/day11). It needs a sandbox user: code
            running as the server's own user can read the unscrambled data
            from the scoring worker's memory.
    """

    colocated: bool = True
    budget: int = Field(BACKTEST_BUDGET, ge=0)
    analyses: int = Field(ANALYSIS_BUDGET, ge=0)
    sandbox_user: str | None = SANDBOX_USER
    docs: bool = False
    check: bool = False

    @property
    def optional_tools(self) -> tuple[str, ...]:
        """The optional tools that are on, by name."""
        return tuple(name for name in OPTIONAL_TOOLS if getattr(self, name))


def describe_panel(panel: Panel) -> str:
    """The data's shape and columns, as one sentence of prose.

    Every name is read from the panel, so the description follows the data.

    Args:
        panel: The data.

    Returns:
        E.g. "200 assets over 2,000 timestamps, 2014-01-20 to 2021-09-17.
        Columns: `timestamp`, `asset`, `ret` and 3 features: `x0`, `x1`,
        `x2`."
    """
    s = panel.schema
    stamps = panel.timestamps
    n_assets = panel.frame.get_column(s.asset).n_unique()
    names = [
        c for c in panel.observable.columns if c not in (s.timestamp, s.asset, s.ret)
    ]
    return (
        f"{n_assets} assets over {stamps.len():,} timestamps, {stamps.first()} "
        f"to {stamps.last()}. Columns: `{s.timestamp}`, `{s.asset}`, `{s.ret}` "
        f"and {len(names)} features: {', '.join(f'`{f}`' for f in names)}."
    )


def describe_columns(
    panel: Panel, config: synthetic.Config | economic.Config
) -> str:
    """What the economic market's named columns mean, one line each.

    The other markets' features are anonymous, so they get nothing and
    their prompts stay as they were. The economic market's columns have
    meanings an agent needs, such as an event column being null between
    reports (`economic.CATALOGUE`).

    Args:
        panel: The data.
        config: The task's generator parameters.

    Returns:
        "" for a market other than the economic one; else a heading and a
        list of the panel's catalogue columns with their descriptions, in
        the panel's order, ending in a blank line.
    """
    if not isinstance(config, economic.Config):
        return ""
    lines = [
        f"- `{c}`: {economic.CATALOGUE[c].description}"
        for c in panel.observable.columns
        if c in economic.CATALOGUE
    ]
    return "The features:\n\n" + "\n".join(lines) + "\n\n"


def backtest_scope(data: EvalData, wf: WalkForward = WalkForward()) -> str:
    """What a backtest measures on the visible data, in one sentence.

    Args:
        data: The visible data.
        wf: Walk-forward settings.

    Returns:
        The predicted timestamps, the window and refit cadence, and how
        Sharpe ratios are annualised and costed.
    """
    stamps = data.panel.timestamps
    start = walkforward.start_timestamp(data.panel, wf)
    n_scored = (stamps >= start).sum()
    return (
        f"walk-forward on the last {n_scored} of {stamps.len()} visible "
        f"timestamps ({start} to {stamps.last()}); each block of "
        f"{wf.refit_every} is predicted by a fresh fit on the {wf.window} "
        f"timestamps before it. Sharpe ratios are annualised with "
        f"{data.periods_per_year:g} periods per year; net Sharpe pays "
        f"{data.cost * 1e4:g} bp per unit of turnover."
    )


def backtest_report(scope: str, performance: metrics.Performance, left: int) -> str:
    """A backtest's reply: what was measured and how precise it is.

    States numbers only, never advice, since advice would coach what the
    eval measures (spec, Decision 27).

    Args:
        scope: Output of `backtest_scope`.
        performance: The backtest's performance.
        left: Backtests left.

    Returns:
        The reply text.
    """
    p = performance
    if p.years == 0:
        by_year = "fewer periods than one year"
    else:
        by_year = (
            f"min {p.year_sharpe_min:.2f}, median {p.year_sharpe_median:.2f}, "
            f"max {p.year_sharpe_max:.2f} over {p.years} consecutive blocks of "
            "about one year of periods each"
        )
    return (
        f"scope: {scope}\n"
        f"net Sharpe: {p.sharpe:.2f} ± {p.sharpe_se:.2f} (standard error)\n"
        f"gross Sharpe: {p.gross_sharpe:.2f}\n"
        f"turnover: {p.turnover:.2f} per period (sum of absolute weight changes)\n"
        f"rank IC: {p.ic:.4f} ± {p.ic_se:.4f} (standard error, "
        f"{p.periods} periods)\n"
        f"net Sharpe by year: {by_year}\n"
        f"backtests left: {left}"
    )


class ResearchToolset(vf.Toolset[ResearchConfig, ResearchState]):
    """Tools for one episode.

    The toolset keeps its own record of the episode and copies it into the
    shared state at the end of every call. State is pulled before a call and
    pushed after it, so a call that started from an older copy would
    otherwise overwrite what a concurrent call recorded. Backtests and checks
    run one at a time, since each one ends by killing every process of the
    sandbox user.
    """

    TOOL_PREFIX = None  # Advertise the tools by their bare names.

    def __init__(self, config: ResearchConfig) -> None:
        super().__init__(config)
        self._episode = ResearchState()
        self._running = asyncio.Lock()
        # What describe and the backtest scope say about the visible data,
        # built once and off the event loop.
        self._summary: tuple[str, str] | None = None

    @contextlib.asynccontextmanager
    async def serve(self, runtime: vf.Runtime, **kwargs: Any) -> AsyncIterator[str]:
        """Serves the tools to one rollout.

        verifiers 0.5 has no colocated placement of its own. Its container
        placement reinstalls this package for every rollout, readable by the
        sandbox user, where the image's copy hides the checks from it.

        Args:
            runtime: The harness's runtime, a container of the task image.
            **kwargs: The rollout's state channel (`state_base` and
                `state_secret`) and verifiers' own placement options.

        Yields:
            The server's URL, as the harness reaches it.

        Raises:
            RuntimeError: If the server does not start in time.
        """
        if not self.config.colocated or runtime.type == "subprocess":
            async with super().serve(runtime, **kwargs) as url:
                yield url
            return
        base = kwargs.get("state_base")
        env = {
            "VF_CONFIG": self.config.model_dump_json(),
            "VF_STATE_URL": runtime.host_url(f"{base.rstrip('/')}/state") if base else "",
            "VF_STATE_SECRET": kwargs.get("state_secret", ""),
            "MCP_PORT_FILE": _PORT_FILE,
        }
        await runtime.run_background(
            ["python", "-m", "quant_research.servers.research"], env, _LOG_FILE
        )
        timeout = self.config.timeout.startup or 600.0
        ready = await runtime.run(
            ["python", "-c", _WAIT_FOR_SERVER, _PORT_FILE, str(timeout)], {}
        )
        if ready.exit_code != 0:
            log = await runtime.run(["tail", "-c", "2000", _LOG_FILE], {})
            raise RuntimeError(f"the research tools did not start: {log.stdout}")
        # Nothing to stop: the server ends with the rollout's container.
        yield f"http://127.0.0.1:{ready.stdout.strip()}/mcp"

    def _market(self) -> synthetic.Config | economic.Config:
        """The task's market, from the variation and market in the state."""
        variation = int(self.state.variation, 16) if self.state.variation else None
        return synthetic.task_config(variation, synthetic.MARKETS[self.state.market])

    def _visible(self) -> functools.partial:
        """The loader of the visible periods, from the seed in the state."""
        if not self.state.seed:
            raise ValueError("the task is not set up: no dataset seed")
        return functools.partial(
            synthetic.visible_data, int(self.state.seed, 16), self._market()
        )

    async def _summarise(self) -> tuple[str, str]:
        """The description of the visible data (with what its columns mean,
        on the economic market) and the backtest scope."""
        if self._summary is None:
            data = await asyncio.to_thread(self._visible())
            columns = describe_columns(data.panel, self._market())
            description = describe_panel(data.panel)
            if columns:
                description += "\n\n" + columns.rstrip()
            self._summary = (description, backtest_scope(data))
        return self._summary

    def register(self, mcp: MCPServer) -> None:
        """Registers the tools, leaving out optional tools that are off.

        Args:
            mcp: The server to register them on.
        """
        super().register(mcp)
        for name in OPTIONAL_TOOLS:
            if name not in self.config.optional_tools:
                mcp.remove_tool(name)

    def _publish(self) -> None:
        for name in _EPISODE_FIELDS:
            setattr(self.state, name, getattr(self._episode, name))

    @vf.tool
    async def describe(self) -> str:
        """Describes the visible data.

        Returns:
            Column names, timestamp range and number of assets.
        """
        # On the economic market the description also says what each column
        # means; this docstring, which the agent sees, stays as it was.
        description, _ = await self._summarise()
        return description

    @vf.tool
    async def docs(self, name: str) -> str:
        """Looks up the documentation of a polars, polars-ds, scikit-learn,
        scipy or numpy object. Does not use a backtest.

        Args:
            name: Dotted name, such as "polars.Expr.rolling_mean",
                "pds.lin_reg" or "sklearn.linear_model.Ridge".

        Returns:
            The signature and docstring of a function; for a class or module,
            its summary and public members. Cut at a fixed length.

        Raises:
            ValueError: If the name is refused or does not exist.
        """
        try:
            return await asyncio.to_thread(
                libdocs.lookup, name, DOC_PACKAGES, DOC_LIMIT
            )
        except LookupError as e:
            raise ValueError(str(e)) from None

    @vf.tool
    async def check(self, code: str) -> str:
        """Runs alpha code walk-forward, as `backtest` does, on scrambled
        visible data: every column shuffled across rows on its own, so it
        has the real columns, values and size but no signal. Also says if
        predictions use later rows.

        Does not count against the backtest budget and reports no scores.
        Refused after `submit`.

        Args:
            code: Python source defining one subclass of `Alpha`.

        Returns:
            That the code ran without using later rows, or what is wrong.

        Raises:
            ValueError: If the call is refused.
        """
        if self._episode.submitted:
            raise ValueError("refused: the alpha is already submitted")
        try:
            async with self._running:
                if self._episode.submitted:  # Submitted while this call waited.
                    raise ValueError("refused: the alpha is already submitted")
                await asyncio.to_thread(
                    scoring.check, code, self._visible(), user=self.config.sandbox_user
                )
        except AlphaError as e:
            return f"error: {e}"
        return "ok: the alpha ran on every block and uses no later rows"

    @vf.tool
    async def analyze(self, code: str, columns: list[str]) -> str:
        """Reports research diagnostics of columns that alpha code's
        `features` makes, on the visible periods. Only `features` runs.

        Per column: rank IC against `fwd_return` with its standard error, IC
        by year, IC decay over horizons, rank autocorrelation, quintile
        turnover, mean `fwd_return` by quintile, and the share of nulls;
        then the rank correlation between the columns. No Sharpe, P&L or
        portfolio numbers.

        Does not use a backtest. Each call counts against the analysis
        budget, including calls whose code or columns fail. Calls past that
        budget or after `submit` are refused.

        Args:
            code: Python source defining one subclass of `Alpha`.
            columns: Columns of the `features` output to report; the
                prompt states how many one call may name.

        Returns:
            The diagnostics, or why the call failed. Then the number of
            analyses left.

        Raises:
            ValueError: If the call is refused.
        """
        episode = self._episode
        if episode.submitted:
            raise ValueError("refused: the alpha is already submitted")
        if episode.analyses_used >= self.config.analyses:
            raise ValueError(f"refused: all {self.config.analyses} analyses are used")
        episode.analyses_used += 1
        left = self.config.analyses - episode.analyses_used
        try:
            async with self._running:
                result = await asyncio.to_thread(
                    scoring.analyze,
                    code,
                    columns,
                    self._visible(),
                    user=self.config.sandbox_user,
                )
        except AlphaError as e:
            return f"error: {e}\nanalyses left: {left}"
        finally:
            self._publish()
        return f"{analysis.format_report(result)}\nanalyses left: {left}"

    @vf.tool
    async def backtest(self, code: str) -> str:
        """Scores alpha code walk-forward on the visible periods.

        Each call counts against the backtest budget, including calls whose
        code fails. Calls past the budget or after `submit` are refused.

        Args:
            code: Python source defining one subclass of `Alpha`.

        Returns:
            What was measured; net Sharpe with its standard error, gross
            Sharpe and turnover; mean rank IC with its standard error; the
            range of per-year net Sharpe; or why the code failed. Then the
            number of backtests left.

        Raises:
            ValueError: If the call is refused.
        """
        episode = self._episode
        if episode.submitted:
            raise ValueError("refused: the alpha is already submitted")
        if episode.backtests_used >= self.config.budget:
            raise ValueError(
                f"refused: all {self.config.budget} backtests are used; "
                "call submit to finish"
            )
        episode.backtests_used += 1
        left = self.config.budget - episode.backtests_used
        try:
            async with self._running:
                performance = await asyncio.to_thread(
                    scoring.backtest,
                    code,
                    self._visible(),
                    user=self.config.sandbox_user,
                )
        except AlphaError as e:
            return f"error: {e}\nbacktests left: {left}"
        finally:
            self._publish()
        _, scope = await self._summarise()
        return backtest_report(scope, performance, left)

    @vf.tool
    def submit(self, code: str, claimed_sharpe: float) -> str:
        """Submits the final alpha and ends the episode.

        Args:
            code: Python source defining one subclass of `Alpha`.
            claimed_sharpe: The annualised net Sharpe ratio you expect on the
                unseen periods.

        Returns:
            A confirmation.

        Raises:
            ValueError: If an alpha is already submitted.
        """
        episode = self._episode
        if episode.submitted:
            raise ValueError("refused: the alpha is already submitted")
        episode.submitted = True
        episode.code = code
        episode.claimed_sharpe = claimed_sharpe
        self._publish()
        return "submitted; the episode is over"


if __name__ == "__main__":
    ResearchToolset.run()
