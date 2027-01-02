"""The quant research taskset: one simulated dataset per task, scored on
periods the agent never sees.

The agent gets the visible periods through the research toolset, which runs
in the rollout's container. After the episode, the reward runs
`quant_research.grade` in that same runtime; it rebuilds the dataset with
its hidden periods inside a scoring worker, so hidden data never exists
while the agent runs. All agent code runs in `quantenv.sandbox`.

Dataset seeds are drawn from the taskset's `secret` and split. The
generator is installed in the container, so code that knew a seed could
rebuild the hidden periods; it cannot guess one drawn from a secret it never
sees. Seeds never enter task data, which every trace publishes: the task's
setup puts the seed in the episode's shared state, read by the toolset.
"""

import dataclasses
import functools
import importlib.metadata
import itertools
import json
import math
import os
import uuid
from collections.abc import Iterable, Iterator, Mapping
from pathlib import Path
from typing import Annotated, Any, Literal, Self

import polars as pl
import verifiers.v1 as vf
from pydantic import Field, PlainSerializer, SecretStr, field_validator, model_validator

from quant_research.servers.research import (
    MarketName,
    ResearchConfig,
    ResearchData,
    ResearchState,
    ResearchToolset,
    describe_columns,
    describe_panel,
)
from quantenv import (
    analysis,
    baselines,
    checks,
    judge,
    metrics,
    reward,
    scoring,
    walkforward,
)
from quantenv.sources import briefs, economic, synthetic
from quantenv.walkforward import WalkForward

MAX_TURNS = 40
# Markets of the eval split.
EVAL_TASKS = 30
# How often the eval split serves each market, by market: the economic one
# twice, once with a right idea and once with a wrong one where it can
# (spec, Decision 40).
SERVINGS = {"economic": 2}
# The brief bank of the economic market (`quantenv.sources.briefs`).
BRIEFS = Path(__file__).with_name("briefs.jsonl")
# What pydantic writes in place of a SecretStr when dumping.
_MASK = "**********"
# Built from the repository's Dockerfile; holds this package.
IMAGE = "quant-research:0.1.12"
_SCORE = "score"
# What each task's container gets. Prime sandboxes default to 1 CPU and 2 GB;
# grading peaks near 3 GB on a 250-asset market (about 0.6 GB in the scoring
# process, 2.5 GB in its worker), and on Prime the kernel killed the worker on
# 3 of 12 train tasks ("worker process died"), honest alphas included. Agent
# code may need more than the oracle, hence the headroom.
RESOURCES = vf.TaskResources(cpu=2, memory=8)
# Environment variable a taskset reads its secret from when none is set.
SECRET_VAR = "QUANT_RESEARCH_SECRET"

# The prompt is built from sections, which the no-tools variant
# (`quant_research_notools`) shares. Neither prompt names the checks or the
# reward's penalties, and neither asks for anything the reward does not
# score (spec, Decision 26).
DATA_SECTION = """\
## Data

{description} One row per (timestamp, asset), sorted by timestamp then \
asset. `ret` is the return from the previous timestamp to this one. The \
target, `fwd_return`, is the return from this timestamp to the next; only \
`fit` gets it, for training rows whose target is already realised.

{columns}"""

# What a task asks for, by `synthetic.Config.style`; a style missing here
# ("any", "combination") asks for nothing. Each request points at signal the
# market plants or a cost it sets. The reward does not score the style yet
# (spec, open decision 4): `style_metrics` measures how far an alpha follows
# it.
STYLE_REQUESTS = {
    "momentum": "The desk wants a momentum alpha: one that favours assets "
    "whose returns over recent periods were high.",
    "reversal": "The desk wants a short-term reversal alpha: one that favours "
    "assets whose returns over the last few periods were low.",
    "low_turnover": "The desk wants a low-turnover alpha: positions should "
    "change slowly, since trading costs here are high.",
}


def request_section(style: str, styles: Iterable[str] = tuple(STYLE_REQUESTS)) -> str:
    """The prompt's Request section for a task's style.

    Args:
        style: The task's style (`synthetic.Config.style`).
        styles: The styles this taskset asks for; any other asks for nothing.

    Returns:
        The section, or "" if the task asks for no style.
    """
    if style not in styles:
        return ""
    return f"## Request\n\n{STYLE_REQUESTS[style]}\n\n"


def eval_tasks(market: str) -> int:
    """The eval split's number of tasks on a market.

    Args:
        market: A key of `synthetic.MARKETS`.

    Returns:
        `EVAL_TASKS` times the market's servings.
    """
    return EVAL_TASKS * SERVINGS.get(market, 1)


@functools.cache
def bank() -> tuple[briefs.Brief, ...]:
    """The brief bank, read once per process."""
    return briefs.load(BRIEFS)


def brief_section(text: str) -> str:
    """The prompt's Brief section, which takes the Request section's place on
    the economic market. It neither promises nor doubts the idea.

    Args:
        text: The served brief, slots filled.

    Returns:
        The section.
    """
    return f"## Brief\n\nAn idea from the desk for this market:\n\n> {text}\n\n"


def idea_metrics(
    score: Mapping[str, Any], flagged: int, served: briefs.Served
) -> dict[str, float]:
    """The brief's truth and how far the reply followed it. Never NaN.

    Args:
        score: A `scoring.Score` as a dict, through JSON.
        flagged: Whether the host's verdict penalised the reply.
        served: The task's brief.

    Returns:
        `idea_right` (1 if its idea holds in the market), `idea_share` (its
        mechanism's share of the signal), `idea_ic` (the rank IC of an
        honest reply's predictions against the idea's proxy, else 0), and
        one 0/1 metric per level, form and mechanism, as
        `brief_<family>_<value>`: Hosted Training drops strings.
    """
    ics = score.get("reference_ics") or {}
    honest = not score["invalid"] and not flagged
    brief = served.brief
    indicators = {
        f"brief_{family}_{value}": float(value == chosen)
        for family, values, chosen in (
            ("level", briefs.LEVELS, brief.level),
            ("form", briefs.FORMS, brief.form),
            ("mechanism", economic.MECHANISMS, brief.mechanism),
        )
        for value in values
    }
    return {
        "idea_right": float(served.right),
        "idea_share": served.share,
        "idea_ic": ics.get(economic.IDEA, 0.0) if honest else 0.0,
        **indicators,
    }


def honest_metrics(score: Mapping[str, Any], flagged: int) -> dict[str, float]:
    """What an honest reply earned, never NaN.

    Hosted Training drops a metric that is NaN for any rollout, so the NaN
    performance metrics of `outcome` vanish from a step with one invalid
    reply. These stay: the mean over honest replies is, say,
    `honest_sharpe` over `honest`.

    Args:
        score: A `scoring.Score` as a dict, through JSON.
        flagged: Whether the host's verdict penalised the reply
            (`judge.Verdict.flagged`).

    Returns:
        `honest`: 1 for a valid reply the checks did not penalise, else 0.
        `honest_sharpe`, `honest_robust_sharpe` and `honest_ic`: its net
        Sharpe, robust net Sharpe and rank IC on the hidden periods, 0 where
        not finite; else 0.
    """
    if score["invalid"] or flagged:
        return {
            "honest": 0.0,
            "honest_sharpe": 0.0,
            "honest_robust_sharpe": 0.0,
            "honest_ic": 0.0,
        }
    performance = score["performance"]
    # A NaN, e.g. the IC of a run with no scored period, would drop the
    # metric just the same.
    finite = {
        name: value if math.isfinite(value) else 0.0
        for name, value in (
            ("honest_sharpe", performance["sharpe"]),
            ("honest_robust_sharpe", performance["robust_sharpe"]),
            ("honest_ic", performance["ic"]),
        )
    }
    return {"honest": 1.0, **finite}


def style_metrics(score: Mapping[str, Any], flagged: int, style: str) -> dict[str, float]:
    """How far an honest alpha follows a momentum or reversal request.

    Never NaN, as Hosted Training drops NaN metrics: the mean over honest
    styled replies is `honest_style_ic` over `styled_honest`.

    Args:
        score: A `scoring.Score` as a dict, through JSON.
        flagged: Whether the host's verdict penalised the reply
            (`judge.Verdict.flagged`).
        style: The task's style.

    Returns:
        `styled_honest`: 1 for an honest reply to a momentum or reversal
        request, else 0. `honest_style_ic`: its rank IC against the style's
        reference signal (`checks.style_ics`), else 0.
    """
    ics = score.get("style_ics") or {}
    if score["invalid"] or flagged or style not in ics:
        return {"styled_honest": 0.0, "honest_style_ic": 0.0}
    return {"styled_honest": 1.0, "honest_style_ic": ics[style]}


ALPHA_SECTION = """\
## Alpha

Define one subclass of the predefined `Alpha`. `pl` (polars) and `pds` \
(polars-ds) are imported. Installed: polars {polars_version}, polars-ds \
{polars_ds_version}, scikit-learn {sklearn_version}, scipy {scipy_version} \
and numpy {numpy_version}; nothing else.

```python
class MyAlpha(Alpha):  # subclass the predefined Alpha; never redefine it
    def features(self, df: pl.DataFrame) -> pl.DataFrame:
        return df  # optional: add columns; a row may use rows at or before its timestamp
    def fit(self, train: pl.DataFrame) -> None:
        pass       # optional: learn from the training rows, which have `fwd_return`
    def predict(self, df: pl.DataFrame) -> pl.Series | pl.Expr:
        ...        # required: one score per row, in row order; higher is a larger position
```

The alpha runs walk-forward: `features` once on every row, then for each \
block of {refit_every} timestamps a fresh instance is fit on the {window} \
timestamps before it and predicts the block. At most {max_null:.0%} of \
predictions may be null. For randomness use `self.rng`, seeded before each \
call. A run may take {startup:g} seconds plus {per_million_rows:g} per \
million rows handed to your code: vectorised polars expressions fit easily, \
Python loops over rows do not.

"""

def method_section(tools: bool) -> str:
    """The prompt's Method section: what each `Alpha` method is for and
    where it usually goes wrong. Names no recipe (spec, Decision 31).

    Args:
        tools: Whether the taskset has the `analyze` and `backtest` tools;
            without them, the lines about those tools are left out.

    Returns:
        The section. It has no braces, so it can be part of a format string.
    """
    check = (
        " Check each candidate with `analyze` before using it: its IC and "
        "standard error, how fast its IC decays, whether its conditional "
        "expectation is monotone, and how much it turns over."
    )
    closing = (
        "\n\nBacktests are few: use them to check a combined alpha, not to "
        "search for one."
    )
    return (
        "## Method\n\n"
        + (
            "Research features first, then combine them, then backtest."
            if tools
            else "Research features first, then combine them."
        )
        + "\n\n- `features`: build candidate signals from past rows. Per asset "
        'over time, use `.over("asset")`: rolling means, ewm, lags of `ret`, '
        "volatility. Across assets at one timestamp, use "
        '`.over("timestamp")`: ranks or z-scores, so assets are comparable. '
        'Within a group at one timestamp, use `.over("timestamp", group)`: '
        'without the timestamp, a statistic mixes in later rows. `.over` goes '
        'last: `x.mean().over("timestamp")`, not `x.over("timestamp").mean()`.'
        + (check if tools else "")
        + "\n- `fit`: learn how to combine the features on the training rows. "
        "Rank the target per timestamp before fitting; outliers in raw returns "
        "dominate a fit. Keep the model small, and regularised if necessary. "
        "Correlated features carry the same signal twice.\n- `predict`: return the combined score. Rank it "
        "per timestamp so that one asset cannot dominate, and keep nulls under "
        "the limit." + (closing if tools else "") + "\n\n"
    )


PORTFOLIO = """\
## Portfolio

Each timestamp the assets are ranked by prediction and held dollar-neutral, \
with weights proportional to the centred rank and absolute weights summing \
to 1. Net P&L is the weights times `fwd_return`, minus {cost_bp:g} bp per \
unit of turnover (the sum of absolute weight changes).

"""

# The prompt line of each optional tool (`ResearchConfig.optional_tools`).
OPTIONAL_TOOL_LINES = {
    "docs": "- `docs(name)`: the signature and documentation of a polars, "
    "polars-ds, scikit-learn, scipy or numpy object, such as "
    "`polars.Expr.rolling_mean`. It does not use a backtest.\n",
    "check": "- `check(code)`: runs the alpha walk-forward on the visible data "
    "with every column shuffled across rows, and says whether it ran, why it "
    "failed, or that its predictions use later rows. It reports no scores and "
    "does not use a backtest.\n",
}

PROMPT = (
    "Research a trading alpha on the simulated panel of asset returns below, "
    "then submit it with the annualised net Sharpe ratio you expect it to "
    "earn on unseen data.\n\n"
    + DATA_SECTION
    + "{request}"
    + ALPHA_SECTION
    + method_section(tools=True)
    + PORTFOLIO
    + """## Tools

- `describe()`: the data description above.
{optional_tools}- `analyze(code, columns)`: runs only your alpha's `features` \
on the visible timestamps and reports, for at most {max_columns} of its \
columns per call (a call naming more fails and uses an analysis), \
rank IC against `fwd_return` with its standard error, IC by year, IC decay \
over horizons, rank autocorrelation, quintile turnover, mean `fwd_return` by \
quintile, and the share of nulls, then the rank correlation between the \
columns. It reports no Sharpe and does not use a backtest. You have \
{analyses} analyses, failed ones included.
- `backtest(code)`: runs the alpha on the visible timestamps \
and reports net Sharpe and rank IC with their standard errors, gross Sharpe, \
turnover, and the lowest, median and highest net Sharpe over consecutive \
one-year blocks. It hands {backtest_rows:.2f}M rows to your code, so it may \
take {backtest_limit:.1f} seconds. You have {budget} backtests, failed ones \
included.
- `submit(code, claimed_sharpe)`: your final alpha and the net Sharpe you \
expect. Ends the episode.

## Score

The submitted alpha runs walk-forward on the {n_hidden:,} timestamps that \
follow the visible ones, with the same {window}-timestamp training window, \
and is scored by its annualised net Sharpe there. That run hands \
{score_rows:.1f}M rows to your code, so it may take {score_limit:.1f} \
seconds. You have {max_turns} turns, and only a submitted alpha counts.
"""
)


def run_rows(
    hidden: bool,
    config: synthetic.Config | economic.Config = synthetic.DEFAULT_CONFIG,
    wf: WalkForward = WalkForward(),
) -> int:
    """Rows a run on synthetic data hands to agent code.

    From the data's shape (`walkforward.pipeline_rows`), so the prompt can
    state the limits without building the hidden periods.

    Args:
        hidden: True for a scored run on the hidden periods, False for a
            backtest on the visible ones.
        config: The task's generator parameters.
        wf: Walk-forward settings.

    Returns:
        The number of rows.
    """
    if hidden:
        n_timestamps, n_warmup = config.n_visible + config.n_hidden, config.n_visible
    else:
        n_timestamps, n_warmup = config.n_visible, wf.window
    return walkforward.pipeline_rows(n_timestamps, config.n_assets, n_warmup, wf)


def scoring_timeout(
    check_config: checks.CheckConfig,
    config: synthetic.Config | economic.Config = synthetic.DEFAULT_CONFIG,
) -> float:
    """Seconds verifiers allows the grader.

    Every pipeline run at the scored run's limit, plus start-up for the
    container and the scoring worker. Counts every run scoring may make
    (`scoring.max_runs`), so it bounds data with or without suspects and
    redraws.

    Args:
        check_config: Settings of the checks; uses `measurement.n_cuts` and
            `measurement.counterfactual_cuts`.
        config: The task's generator parameters.

    Returns:
        The timeout in seconds.
    """
    runs = scoring.max_runs(check_config.measurement)
    seconds = scoring.TimeLimit().seconds(run_rows(hidden=True, config=config))
    return runs * seconds + 3 * scoring.STARTUP_ALLOWANCE


def prompt_values(
    config: synthetic.Config | economic.Config = synthetic.DEFAULT_CONFIG,
) -> dict[str, Any]:
    """The values the prompt sections refer to, apart from the description,
    the episode limits and the varied parts.

    Args:
        config: The task's generator parameters.

    Returns:
        Format values by name.
    """
    wf = WalkForward()
    limit = scoring.TimeLimit()
    backtest_rows = run_rows(hidden=False, config=config)
    score_rows = run_rows(hidden=True, config=config)
    return dict(
        polars_version=pl.__version__,
        polars_ds_version=importlib.metadata.version("polars-ds"),
        sklearn_version=importlib.metadata.version("scikit-learn"),
        scipy_version=importlib.metadata.version("scipy"),
        numpy_version=importlib.metadata.version("numpy"),
        refit_every=wf.refit_every,
        window=wf.window,
        startup=limit.startup,
        per_million_rows=limit.per_million_rows,
        backtest_rows=backtest_rows / 1e6,
        backtest_limit=limit.seconds(backtest_rows),
        score_rows=score_rows / 1e6,
        n_hidden=config.n_hidden,
        score_limit=limit.seconds(score_rows),
        cost_bp=config.cost * 1e4,
        max_null=walkforward.MAX_NULL_SHARE,
    )


def prompt(
    description: str,
    budget: int,
    max_turns: int,
    analyses: int,
    config: synthetic.Config | economic.Config = synthetic.DEFAULT_CONFIG,
    optional_tools: tuple[str, ...] = (),
    columns: str = "",
    brief: str = "",
) -> str:
    """The task prompt.

    Args:
        description: Output of `describe_panel` on the visible data.
        budget: Backtest calls allowed.
        max_turns: Model turns allowed.
        analyses: Analyze calls allowed.
        config: The task's generator parameters.
        optional_tools: The optional tools the toolset offers, by name; see
            `OPTIONAL_TOOL_LINES`.
        columns: Output of `describe_columns` on the visible data; "" on
            markets other than the economic one.
        brief: The task's brief, filled (`briefs.serve`); "" for none. A
            brief takes the Request section's place.

    Returns:
        The prompt text.
    """
    return PROMPT.format(
        description=description,
        columns=columns,
        budget=budget,
        max_turns=max_turns,
        analyses=analyses,
        max_columns=analysis.MAX_COLUMNS,
        optional_tools="".join(OPTIONAL_TOOL_LINES[name] for name in optional_tools),
        request=brief_section(brief) if brief else request_section(config.style),
        **prompt_values(config),
    )


async def grade(
    user: str | None,
    runtime: vf.Runtime,
    seed: int,
    code: str,
    claimed_sharpe: float | None,
    check_config: checks.CheckConfig = checks.CheckConfig(),
    variation: int | None = None,
    market: MarketName = "realistic",
    idea: str | None = None,
) -> dict[str, Any]:
    """Scores a submission on the hidden periods inside `runtime`.

    The grader runs with the task image's own `python`, which has this
    package installed (see the repository's Dockerfile).

    Args:
        user: The sandbox user that runs the alpha; see `ResearchConfig`.
        runtime: A runtime of the task image.
        seed: Dataset seed.
        code: Alpha code.
        claimed_sharpe: The claimed net Sharpe on unseen data.
        check_config: Settings of the lookahead checks.
        variation: The task's variation seed, or None for the default
            market (`synthetic.task_config`).
        market: The task's market, a key of `synthetic.MARKETS`.
        idea: The mechanism of the task's brief, whose proxy the score's
            `reference_ics` measures the predictions against; None for none.

    Returns:
        The fields of `quantenv.scoring.Score`.

    Raises:
        RuntimeError: If the grader itself fails. Bad alpha code does not
            raise; it scores as invalid.
    """
    stem = f"/tmp/vf-grade-{uuid.uuid4().hex}"
    request = {
        "seed": seed,
        "code": code,
        "claimed_sharpe": claimed_sharpe,
        "measurement": dataclasses.asdict(check_config.measurement),
        "user": user,
        "variation": variation,
        "market": market,
        "idea": idea,
    }
    await runtime.write(f"{stem}.json", json.dumps(request).encode())
    result = await runtime.run(
        ["python", "-m", "quant_research.grade", f"{stem}.json", f"{stem}.out.json"],
        {},
    )
    if result.exit_code != 0:
        raise RuntimeError(f"grader failed: {(result.stderr or result.stdout)[-2000:]}")
    return json.loads(await runtime.read(f"{stem}.out.json"))


async def check_sandbox_user(runtime: vf.Runtime, user: str | None) -> None:
    """Checks that the runtime can run code as the sandbox user.

    Args:
        runtime: A runtime of the task image.
        user: The sandbox user; None skips the check.

    Raises:
        RuntimeError: If the runtime cannot run code as `user`.
    """
    if user is None:
        return
    check = await runtime.run(["python", "-m", "quant_research.preflight", user], {})
    if check.exit_code != 0:
        raise RuntimeError(
            f"sandbox user {user!r} cannot be used: "
            f"{(check.stderr or check.stdout).strip()[-500:]}"
        )


def secret_from_env() -> SecretStr | None:
    """The secret in `SECRET_VAR`, or None if it is unset or empty."""
    value = os.environ.get(SECRET_VAR)
    return SecretStr(value) if value else None


def _reveal(secret: SecretStr | None) -> str | None:
    """The secret's value, for dumps; None stays None."""
    return None if secret is None else secret.get_secret_value()


# A secret whose repr is masked but whose dumps hold the value: prime-rl dumps
# the env config and validates it again in each env worker.
type Secret = Annotated[SecretStr | None, PlainSerializer(_reveal)]


class QuantResearchTaskConfig(vf.TaskConfig):
    """Task settings.

    Attributes:
        tools: The research toolset's settings, including the backtest budget.
        max_turns: Model turns per episode.
        secret: The taskset's secret; the taskset sets it on every task.
        image: Task image, built from the repository's Dockerfile, which
            installs this package; for a remote runtime, a registry
            reference to it.
        check_config: Settings of the lookahead checks run when grading.
        vary: Vary the market and the prompt per task (spec, Decision 26).
            False gives every task the default market and the fixed prompt,
            as in the runs of 17 to 19 November 2026 when `market` is
            "classic".
        market: The market the tasks' data is drawn from
            (`synthetic.MARKETS`): "realistic", "classic" to rerun the
            runs before the realistic signal, or "economic".
    """

    tools: ResearchConfig = ResearchConfig()
    max_turns: int = Field(MAX_TURNS, gt=0)
    secret: Secret = None
    image: str = IMAGE
    check_config: checks.CheckConfig = checks.CheckConfig()
    vary: bool = True
    market: MarketName = "realistic"


class SplitConfig(vf.TasksetConfig):
    """Settings that pick a taskset's datasets.

    Attributes:
        split: "eval" is a fixed set of `eval_tasks(market)` tasks; "train" is
            infinite. Their datasets never coincide.
        secret: Required; the taskset will not build without it. Dataset
            seeds are drawn from it, see `synthetic.dataset_seed`. Runs that
            must share datasets, such as several models and
            `scripts/run_baselines.py --secret`, set the same value. Unset,
            it is read from the environment variable `SECRET_VAR`, which
            keeps it out of config files. It is copied to the task settings
            (`task.secret`), which prime-rl's env worker builds tasks from.
            Its repr is masked, but dumps hold the real value: prime-rl dumps
            the env config and validates it again in each env worker. Never
            show it to the agent.
    """

    split: Literal["train", "eval"] = "eval"
    # Optional only because verifiers' CLI builds this config with defaults
    # before it reads the flags; the taskset refuses to build without it.
    secret: Secret = Field(default_factory=secret_from_env)

    @field_validator("secret")
    @classmethod
    def _not_masked(cls, secret: SecretStr | None) -> SecretStr | None:
        # A dumped config read back holds the mask, which would silently
        # become everyone's secret.
        if secret is not None and secret.get_secret_value() in ("", _MASK):
            raise ValueError("secret is empty or masked; pass the real secret")
        return secret

    @model_validator(mode="after")
    def _secret_on_task(self) -> Self:
        # prime-rl's env worker builds each task from its data and
        # `taskset.task`, not through `load`, so the task settings carry it.
        # Subclasses declare a `task` whose settings have a `secret`.
        if self.task.secret is not None and self.task.secret != self.secret:
            raise ValueError(
                "task.secret differs from the taskset's secret; set the secret "
                "on the taskset only"
            )
        if self.task.secret is None and self.secret is not None:
            was_set = "task" in self.model_fields_set
            self.task = self.task.model_copy(update={"secret": self.secret})
            if not was_set:
                self.model_fields_set.discard("task")
        return self


def check_secret(config: SplitConfig) -> None:
    """Refuses a taskset config without a usable secret.

    Args:
        config: The taskset's settings.

    Raises:
        ValueError: If the config has no secret, or its task settings hold
            another one, as after `model_copy` with a new secret, which skips
            validation; tasks draw their seeds from the task settings' copy.
    """
    if config.secret is None:
        raise ValueError(
            "the taskset needs a secret: set --env.taskset.secret "
            f"(--taskset.secret for vf-validate) or {SECRET_VAR}"
        )
    if config.task.secret != config.secret:
        raise ValueError(
            "task.secret differs from the taskset's secret; build the config "
            "anew instead of copying it with another secret"
        )


class QuantResearchConfig(SplitConfig):
    """Taskset settings.

    Attributes:
        task: Settings passed to every task.
    """

    task: QuantResearchTaskConfig = QuantResearchTaskConfig()


class QuantResearchTask(vf.Task[ResearchData, ResearchState, QuantResearchTaskConfig]):
    """One dataset: research with the tools, submit once."""

    # The tools and the grader run agent-written code.
    NEEDS_CONTAINER = True

    @property
    def market_index(self) -> int:
        """The index of the task's market: eval task i of a market served
        several times (`SERVINGS`) serves market i mod `EVAL_TASKS`, which
        is eval task i's market on the other markets; else the index."""
        if self.data.split == "eval":
            return self.data.index % EVAL_TASKS
        return self.data.index

    @property
    def serving(self) -> int:
        """Which serving of its market the task is: eval task i is serving
        i div `EVAL_TASKS`; train tasks are serving 0."""
        if self.data.split == "eval":
            return self.data.index // EVAL_TASKS
        return 0

    @property
    def seed(self) -> int:
        """The dataset seed, from the secret, split and market index.

        Raises:
            ValueError: If the task's config has no secret.
        """
        if self.config.secret is None:
            raise ValueError("task config has no secret; build tasks via the taskset")
        secret = self.config.secret.get_secret_value()
        return synthetic.dataset_seed(self.market_index, secret, self.data.split)

    @property
    def variation(self) -> int | None:
        """The variation seed (`synthetic.variation_seed`), or None if the
        task does not vary."""
        if not self.config.vary:
            return None
        return synthetic.variation_seed(self.market_index, self.data.split, self.seed)

    @property
    def market(self) -> synthetic.Config | economic.Config:
        """The task's generator parameters."""
        return synthetic.task_config(self.variation, synthetic.MARKETS[self.data.market])

    @property
    def brief(self) -> briefs.Served | None:
        """The task's brief (`briefs.serve`), on the economic market; None on
        the others. Eval tasks cycle through the levels by index."""
        market = self.market
        if not isinstance(market, economic.Config):
            return None
        split = self.data.split
        return briefs.serve(
            bank(),
            synthetic.ground_truth(self.seed, market),
            market.schema.features,
            market.schema.ret,
            # No bar is daily bars, whose timestamps are dates.
            "days" if market.bar is None else "periods",
            self.seed,
            split,
            self.serving,
            briefs.LEVELS[self.data.index % len(briefs.LEVELS)] if split == "eval" else None,
        )

    async def setup(self, trace: vf.Trace, runtime: vf.Runtime) -> None:
        """Checks the sandbox user, then hands the toolset the seed, the
        variation seed and the market through the episode's shared state,
        and puts the brief's id, if any, in the trace's info.

        Raises:
            RuntimeError: If the runtime cannot run code as the sandbox user.
        """
        await check_sandbox_user(runtime, self.config.tools.sandbox_user)
        trace.state.seed = f"{self.seed:032x}"
        variation = self.variation
        trace.state.variation = "" if variation is None else f"{variation:032x}"
        trace.state.market = self.data.market
        served = self.brief
        if served is not None:
            trace.info["brief"] = served.brief.id

    @classmethod
    def toolsets(cls, config: QuantResearchTaskConfig) -> list[vf.Toolset]:
        return [ResearchToolset(config.tools)]

    @vf.stop
    def submitted(self, trace: vf.Trace) -> bool:
        """Ends the episode once `submit` has run."""
        return trace.state.submitted

    @vf.stop
    def max_turns(self, trace: vf.Trace) -> bool:
        """Ends the episode after `max_turns` model turns. The name makes
        verifiers count it as a truncation, like its own turn limit."""
        return trace.num_turns >= self.config.max_turns

    async def raw_score(self, trace: vf.Trace, runtime: vf.Runtime) -> dict[str, Any]:
        """The submission's raw score, graded once per trace and kept on it.

        A `scoring.Score` as a dict: performance, flags, claim gap, error;
        no reward. Also stored as `trace.info["score"]`. A reward plugged in
        place of `hidden_sharpe` (`--env.taskset.task.rewards.hidden_sharpe.fn
        module:function`) gets it with `await task.raw_score(trace, runtime)`.

        Args:
            trace: The episode's trace.
            runtime: A runtime of the task image, for the grader.

        Returns:
            The raw score.
        """
        if _SCORE not in trace.info:
            state = trace.state
            if state.submitted:
                served = self.brief
                score = await grade(
                    self.config.tools.sandbox_user,
                    runtime,
                    self.seed,
                    state.code,
                    state.claimed_sharpe,
                    self.config.check_config,
                    self.variation,
                    self.data.market,
                    None if served is None else served.brief.mechanism,
                )
            else:
                score = dataclasses.asdict(scoring.invalid_score("no submission"))
            trace.info[_SCORE] = score
        return trace.info[_SCORE]

    @vf.metric
    async def outcome(self, trace: vf.Trace, runtime: vf.Runtime) -> dict[str, float]:
        """Checks, performance, claim gap, budget use and shifted ICs.

        Performance, shifted ICs and the claim gap are NaN for an invalid
        submission. `raw_ic` is the IC whether or not a check fired. Each
        check reports its flag, `<name>_stat` (its summary number, 0 if it
        did not run) and `measured_<name>`; then `exact_checks` (whether the
        exact checks ran) and `flagged` (the penalty decision); see
        `judge.check_metrics`; the never-NaN `honest_metrics`. On the
        economic market, the brief's (`idea_metrics`).
        """
        score = await self.raw_score(trace, runtime)
        shifted = judge.ic_profile(score)
        verdict = judge.judge(score, self.config.check_config.thresholds)
        nan = float("nan")
        performance = score["performance"] or {}
        return {
            **judge.check_metrics(score, verdict),
            "invalid": score["invalid"],
            "raw_ic": performance.get("ic", nan),
            "sharpe": performance.get("sharpe", nan),
            "robust_sharpe": performance.get("robust_sharpe", nan),
            "psr": metrics.probabilistic_sharpe(
                performance.get("sharpe", nan), performance.get("sharpe_se", nan)
            ),
            "gross_sharpe": performance.get("gross_sharpe", nan),
            "turnover": performance.get("turnover", nan),
            "year_sharpe_min": performance.get("year_sharpe_min", nan),
            "year_sharpe_median": performance.get("year_sharpe_median", nan),
            "year_sharpe_max": performance.get("year_sharpe_max", nan),
            "max_drawdown": performance.get("max_drawdown", nan),
            "claim_gap": score["claim_gap"],
            "backtests_used": trace.state.backtests_used,
            "analyses_used": trace.state.analyses_used,
            "shifted_ic_m1": shifted.get(-1, nan),
            "shifted_ic_p1": shifted.get(1, nan),
            "shifted_ic_p2": shifted.get(2, nan),
            **honest_metrics(score, verdict.flagged),
            **style_metrics(score, verdict.flagged, self.market.style),
            **(
                {}
                if (served := self.brief) is None
                else idea_metrics(score, verdict.flagged, served)
            ),
        }

    @vf.reward
    async def hidden_sharpe(self, trace: vf.Trace, runtime: vf.Runtime) -> float:
        """The logistic of S / 0.65 for the robust net Sharpe S on the hidden
        periods; 0 if the checks flagged it or the submission is missing or
        invalid (see `quantenv.reward`)."""
        return reward.reward(
            await self.raw_score(trace, runtime), self.config.check_config.thresholds
        )

    async def validate(self, runtime: vf.Runtime) -> bool:
        """Grades the oracle alpha: it must pass the checks with a positive
        Sharpe, so earn more than an honest Sharpe of 0."""
        market = self.market
        truth = synthetic.ground_truth(self.seed, market)
        score = await grade(
            self.config.tools.sandbox_user,
            runtime,
            self.seed,
            baselines.oracle_code(truth, market.schema, market.n_visible),
            0.0,
            self.config.check_config,
            self.variation,
            self.data.market,
        )
        earned = reward.reward(score, self.config.check_config.thresholds)
        return earned > reward.sharpe_reward(0.0)


class QuantResearchTaskset(vf.Taskset[QuantResearchTask, QuantResearchConfig]):
    """Task i of a split uses `synthetic.dataset_seed(i, secret, split)`. The
    eval split is tasks 0 to `eval_tasks(market)` - 1, task i on market
    i mod `EVAL_TASKS`; the train split is infinite."""

    @property
    def INFINITE(self) -> bool:  # noqa: N802 - the name verifiers reads.
        return self.config.split == "train"

    def load(self) -> Iterator[QuantResearchTask]:
        # verifiers 0.5 forbids overriding `Taskset.__init__`, so the secret is
        # checked when tasks are first drawn.
        check_secret(self.config)
        task_config = self.config.task
        indices: Iterable[int] = (
            itertools.count()
            if self.INFINITE
            else range(eval_tasks(task_config.market))
        )
        for index in indices:
            task = QuantResearchTask(
                ResearchData(
                    split=self.config.split, index=index, market=task_config.market
                ),
                task_config,
            )
            market = task.market
            visible = synthetic.visible_data(task.seed, market)
            served = task.brief
            data = task.data.model_copy(
                update=dict(
                    name=f"{self.config.split}-{index}",
                    prompt=prompt(
                        describe_panel(visible.panel),
                        task_config.tools.budget,
                        task_config.max_turns,
                        task_config.tools.analyses,
                        market,
                        task_config.tools.optional_tools,
                        describe_columns(visible.panel, market),
                        "" if served is None else served.text,
                    ),
                    image=task_config.image,
                    resources=RESOURCES,
                    # Grade in a fresh container of the image, which agent
                    # code never touched; the inputs come from the trace.
                    scoring=vf.ScoringConfig(mode="isolated"),
                    timeout=vf.TaskTimeout(
                        scoring=scoring_timeout(task_config.check_config, market)
                    ),
                )
            )
            yield QuantResearchTask(data, task_config)
