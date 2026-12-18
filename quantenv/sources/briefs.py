"""The brief bank of the economic market: research ideas a task starts from.

A brief is a short text about one return mechanism of `economic.MECHANISMS`,
at one level of vagueness and in one form, optionally with a condition. Texts
name data only through slots (`{revision_column}`, ...), filled with a market's
column names at task time, and a concrete brief's lookback through `{window}`.
Design: `docs/superpowers/specs/2026-12-14-economic-market-design.md`,
"Briefs".
"""

import dataclasses
import hashlib
import json
import re
from collections.abc import Iterable, Mapping
from pathlib import Path

from quantenv.sources import economic

LEVELS = ("vague", "middle", "concrete")
FORMS = ("pm_note", "abstract", "observation", "follow_up")
SPLITS = ("train", "eval")

# The condition a brief may carry, per mechanism: the economically sensible
# one. Low attention slows news's closing (more drift); crowding speeds it,
# so drift is in uncrowded names; attention and crowding scale flow pressure,
# so reversal is in much-traded, crowded names (design, Mechanisms 5 and 6).
CONDITIONS: dict[str, tuple[str, ...]] = {
    "news": ("low_attention", "uncrowded"),
    "value": (),
    "reversal": ("high_attention", "crowded"),
    "factor_momentum": (),
}


def _columns(observes: str, form: str | None = None) -> tuple[str, ...]:
    """The catalogue's columns that observe `observes`, of `form` if given."""
    return tuple(
        name
        for name, spec in economic.CATALOGUE.items()
        if spec.observes == observes and form in (None, spec.form)
    )


# Column slots and the catalogue columns each may be filled with.
# `return_column` takes the panel's return column, from its schema.
SLOTS: dict[str, tuple[str, ...]] = {
    "revision_column": _columns("news", "ema"),
    "surprise_column": _columns("news", "event"),
    "value_column": _columns("value"),
    "attention_column": _columns("attention"),
    "crowding_column": _columns("crowding"),
    "industry_column": ("industry",),
    "size_column": ("market_cap",),
    "return_column": (),
}
# The lookback slot of concrete briefs.
WINDOW = "window"

_SLOT = re.compile(r"\{([A-Za-z0-9_]+)\}")


@dataclasses.dataclass(frozen=True)
class Brief:
    """A brief of the bank.

    Attributes:
        id: `brief_id(text)`.
        mechanism: One of `economic.MECHANISMS`.
        level: One of `LEVELS`.
        form: One of `FORMS`.
        condition: One of `CONDITIONS[mechanism]`, or None.
        text: The text, with slots.
        split: One of `SPLITS`, or "" for a candidate not yet split.
    """

    id: str
    mechanism: str
    level: str
    form: str
    condition: str | None
    text: str
    split: str


def brief_id(text: str) -> str:
    """The id of a text: the first 12 hex digits of its SHA-256.

    Args:
        text: The brief's text; surrounding whitespace is ignored.

    Returns:
        12 lower-case hex digits.
    """
    return hashlib.sha256(text.strip().encode()).hexdigest()[:12]


def slots(text: str) -> set[str]:
    """The names of the slots in a text.

    Args:
        text: A brief's text.

    Returns:
        Every `name` written as `{name}`.
    """
    return set(_SLOT.findall(text))


def fill(text: str, values: Mapping[str, str]) -> str:
    """Fills a text's slots.

    Args:
        text: A brief's text.
        values: The value of each slot.

    Returns:
        The text with every slot replaced.

    Raises:
        KeyError: Naming the first slot `values` lacks.
    """
    missing = [name for name in _SLOT.findall(text) if name not in values]
    if missing:
        raise KeyError(missing[0])
    return _SLOT.sub(lambda m: values[m.group(1)], text)


def example_fill(text: str) -> str:
    """Fills a text with example names, for the checker and the owner's review.

    Each column slot takes its first column, `return_column` "ret" and
    `window` "20".

    Args:
        text: A brief's text with known slots.

    Returns:
        The filled text.
    """
    values = {name: columns[0] for name, columns in SLOTS.items() if columns}
    return fill(text, values | {"return_column": "ret", WINDOW: "20"})


def _check(brief: Brief, line: int) -> None:
    """Raises `ValueError` naming `line` if a record is malformed."""
    if brief.mechanism not in economic.MECHANISMS:
        problem = f"unknown mechanism {brief.mechanism!r}"
    elif brief.level not in LEVELS:
        problem = f"unknown level {brief.level!r}"
    elif brief.form not in FORMS:
        problem = f"unknown form {brief.form!r}"
    elif (
        brief.condition is not None
        and brief.condition not in (CONDITIONS[brief.mechanism])
    ):
        problem = f"condition {brief.condition!r} not allowed for {brief.mechanism}"
    elif brief.split not in SPLITS:
        problem = f"unknown split {brief.split!r}"
    elif brief.id != brief_id(brief.text):
        problem = f"id {brief.id!r} is not the text's"
    else:
        return
    raise ValueError(f"line {line}: {problem}")


def load(path: Path) -> tuple[Brief, ...]:
    """Reads a bank.

    Args:
        path: A JSON Lines file of briefs, as `dump` writes it.

    Returns:
        The briefs, in file order.

    Raises:
        ValueError: Naming the line of a malformed record.
    """
    bank = []
    for line, row in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        brief = Brief(**json.loads(row))
        _check(brief, line)
        bank.append(brief)
    return tuple(bank)


def dump(briefs: Iterable[Brief], path: Path) -> None:
    """Writes a bank, one JSON object per line.

    Args:
        briefs: The briefs; written sorted by mechanism, level, form and id.
        path: The file to write.
    """
    ordered = sorted(briefs, key=lambda b: (b.mechanism, b.level, b.form, b.id))
    path.write_text(
        "".join(json.dumps(dataclasses.asdict(b)) + "\n" for b in ordered),
        encoding="utf-8",
        newline="\n",
    )
