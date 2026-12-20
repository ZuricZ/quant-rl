"""The brief bank of the economic market: research ideas a task starts from.

A brief is a short text about one return mechanism of `economic.MECHANISMS`,
at one level of vagueness and in one form, optionally with a condition. Texts
name data only through slots (`{revision_column}`, ...), filled with a market's
column names at task time, and a concrete brief's lookback through `{window}`.
Design: `docs/superpowers/specs/2026-12-14-economic-market-design.md`,
"Briefs"; a task's brief is picked to fit its market (`serve`, spec,
Decision 40).
"""

import dataclasses
import hashlib
import json
import re
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path

from quantenv.sources import common, economic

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
# Slots any mechanism's brief may use: grouping, size and the return.
_SHARED_SLOTS = ("industry_column", "size_column", "return_column")
# Each mechanism's own column slots. Attention and crowding are conditions,
# so only a mechanism with conditions may use them.
_OWN_SLOTS: dict[str, tuple[str, ...]] = {
    "news": ("revision_column", "surprise_column"),
    "value": ("value_column",),
    "reversal": (),
    "factor_momentum": (),
}
_CONDITION_SLOTS = ("attention_column", "crowding_column")


def allowed_slots(mechanism: str) -> tuple[str, ...]:
    """The column slots a brief about `mechanism` may use.

    A brief that leans on another mechanism's columns points the agent at
    that mechanism, which the checker's label does not catch.

    Args:
        mechanism: One of `economic.MECHANISMS`.

    Returns:
        The slot names, in `SLOTS` order.
    """
    allowed = {*_SHARED_SLOTS, *_OWN_SLOTS[mechanism]}
    if CONDITIONS[mechanism]:
        allowed.update(_CONDITION_SLOTS)
    return tuple(name for name in SLOTS if name in allowed)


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


# A window written out: windows go through `{window}`. A number (in digits or
# words) of time units, maybe "trading" ones; "5d"; "the past quarter"; "half
# a year"; "12-1". A sample length ("40 years of data") is not a window.
_NUMBER = (
    r"(?:\d+|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve"
    r"|fifteen|twenty|thirty|forty|fifty|sixty|ninety|hundred)"
)
_LITERAL_WINDOW = re.compile(
    rf"\b{_NUMBER}[\s-]+(?:(?:trading|calendar|business)[\s-]+)?"
    r"(?:day|week|month|quarter|year|period|bar)s?\b(?!\s+of\s+(?:data|history))"
    r"|\b\d+[dwmy]\b|\b(?:past|last|prior|previous)\s+quarter\b"
    r"|\bhalf\s+a\s+year\b|\b\d+-\d+\b",
    re.IGNORECASE,
)
# Tokens of a formula (spec, check 2).
_FORMULA = re.compile(
    r"[=*/^<>%]| \+ |\bz[- ]?scores?\b|zscore|log\(|ema\(|mean\(|std\(|regress"
    r"|residualis|residualiz|\brank(?:s|ed|ing)?\b|\bdemean(?:s|ed|ing)?\b"
    r"|\bstandardi[sz](?:e|es|ed|ing)\b|\bminus\b|\bdivided?\s+by\b"
    r"|\bquintiles?\b|\bdeciles?\b",
    re.IGNORECASE,
)
# Catalogue names a text must not write out. Names without an underscore
# ("industry", "volume", "turnover") are ordinary words a brief may use.
_COLUMN_NAMES = tuple(name for name in economic.CATALOGUE if "_" in name)
_WORD = re.compile(r"[a-z0-9_{}]+")


def problems(brief: Brief) -> list[str]:
    """The reasons a candidate fails the bank's code checks.

    Args:
        brief: A candidate.

    Returns:
        One reason per failed rule, in rule order; empty if it passes.
    """
    names = slots(brief.text)
    columns = {name for name in names if name != WINDOW}
    bare = _SLOT.sub(" ", brief.text)
    found = [f"unknown slot {name}" for name in sorted(names - {*SLOTS, WINDOW})]
    if "{" in bare or "}" in bare:
        found.append("stray brace")
    found += [
        f"names column {name}"
        for name in _COLUMN_NAMES
        if re.search(rf"\b{name}\b", bare)
    ]
    if _LITERAL_WINDOW.search(brief.text):
        found.append("literal window")
    found += [
        f"slot of another mechanism {name}"
        for name in sorted(columns & SLOTS.keys() - set(allowed_slots(brief.mechanism)))
    ]
    if brief.level == "vague" and names:
        found.append("vague with a slot")
    if (
        brief.level == "middle"
        and columns
        and (WINDOW in names or _FORMULA.search(bare))
    ):
        found.append("gives away")
    if brief.level == "concrete" and not columns:
        found.append("concrete without a slot")
    if brief.condition is not None and brief.condition not in CONDITIONS.get(
        brief.mechanism, ()
    ):
        found.append("condition not allowed")
    return found


def _shingles(text: str) -> set[tuple[str, ...]]:
    """A text's word 3-grams, lower-cased, punctuation dropped, slots kept."""
    words = _WORD.findall(text.lower())
    return {tuple(words[i : i + 3]) for i in range(max(len(words) - 2, 1))}


def near_duplicates(texts: Sequence[str], threshold: float = 0.5) -> set[int]:
    """The texts too like an earlier one (spec, check 4).

    Args:
        texts: Candidate texts, in order of preference.
        threshold: Jaccard similarity of word 3-grams at which a later text
            counts as a duplicate.

    Returns:
        The indices of the later texts of each similar pair.
    """
    kept: list[set[tuple[str, ...]]] = []
    dropped = set()
    for i, text in enumerate(texts):
        grams = _shingles(text)
        if any(len(grams & k) / len(grams | k) >= threshold for k in kept):
            dropped.add(i)
        else:
            kept.append(grams)
    return dropped


def assign_split(
    briefs: Iterable[Brief], eval_share: float = 0.25
) -> tuple[Brief, ...]:
    """Puts each brief in train or eval, by a hash of its id.

    A brief's split depends on it alone, so a rebuilt bank with more texts
    keeps every earlier text's split.

    Args:
        briefs: The briefs.
        eval_share: The expected share of eval briefs.

    Returns:
        The briefs, in order, with `split` set.
    """
    return tuple(
        dataclasses.replace(
            b,
            split="eval"
            if int(hashlib.sha256(b"split:" + b.id.encode()).hexdigest(), 16) / 16**64
            < eval_share
            else "train",
        )
        for b in briefs
    )


def _check(brief: Brief, line: int, splits: tuple[str, ...]) -> None:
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
    elif brief.split not in splits:
        problem = f"unknown split {brief.split!r}"
    elif brief.id != brief_id(brief.text):
        problem = f"id {brief.id!r} is not the text's"
    else:
        return
    raise ValueError(f"line {line}: {problem}")


def load(path: Path, *, candidates: bool = False) -> tuple[Brief, ...]:
    """Reads a bank, or a file of candidates.

    Args:
        path: A JSON Lines file of briefs, as `dump` writes it.
        candidates: Whether the briefs are candidates, not yet split (split
            "").

    Returns:
        The briefs, in file order.

    Raises:
        ValueError: Naming the line of a malformed record.
    """
    bank = []
    for line, row in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        brief = Brief(**json.loads(row))
        _check(brief, line, ("",) if candidates else SPLITS)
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


# Chance that a train task's idea is wrong, where its market has a wrong one
# (spec, Decision 40).
TRAIN_WRONG = 0.3


def right(truth: economic.Truth, mechanism: str) -> bool:
    """Whether an idea about `mechanism` holds in a market: the mechanism is
    on, with its usual sign.

    Args:
        truth: The market.
        mechanism: One of `economic.MECHANISMS`.

    Returns:
        True if it holds; False if the mechanism is off or reversed.
    """
    m = truth.mechanisms[mechanism]
    return m.on and m.sign > 0


def idea_share(truth: economic.Truth, mechanism: str) -> float:
    """How much of the market's signal an idea's mechanism carries.

    Args:
        truth: The market.
        mechanism: One of `economic.MECHANISMS`.

    Returns:
        Its squared column IC over the sum of the active mechanisms'; 0 if
        it is off.
    """
    active = [m.column_ic**2 for m in truth.mechanisms.values() if m.on]
    m = truth.mechanisms[mechanism]
    total = sum(active)
    return m.column_ic**2 / total if m.on and total > 0 else 0.0


@dataclasses.dataclass(frozen=True)
class Served:
    """The brief of one task.

    Attributes:
        brief: The bank's brief.
        text: Its text, with this market's slots filled.
        right: Whether its idea holds in the market (`right`).
        share: Its mechanism's share of the signal (`idea_share`).
    """

    brief: Brief
    text: str
    right: bool
    share: float


def _uniform(what: str, seed: int, split: str, serving: int) -> float:
    """A uniform in [0, 1) for one draw of a task's brief, independent of the
    market's own draws."""
    return common.hash_int(7, "brief", what, seed, split, serving) / 2**56


def _choice[T](u: float, options: Sequence[T]) -> T:
    """The option a uniform picks."""
    return options[int(u * len(options))]


def _fillable(brief: Brief, columns: set[str]) -> bool:
    """Whether a market's columns fill every column slot of a brief."""
    return all(
        name == WINDOW or name == "return_column" or set(SLOTS[name]) & columns
        for name in slots(brief.text)
    )


def serve(
    bank: Sequence[Brief],
    truth: economic.Truth,
    columns: Sequence[str],
    return_column: str,
    unit: str,
    seed: int,
    split: str,
    serving: int = 0,
    level: str | None = None,
) -> Served:
    """Picks a task's brief to fit its market, and fills it.

    The truth first. On eval, the first serving of a market is right and the
    second wrong where the market has a wrong idea; on train, an idea is
    wrong with chance `TRAIN_WRONG` where it can be. A market with no right
    idea (every active mechanism reversed) serves a wrong one. Then the
    mechanism, uniformly among those of that truth (a second serving avoids
    the first's where it can), among those the split has texts for; the
    level; and the text, uniformly among the
    split's texts for the mechanism and level whose slots this market fills.
    With no such text, a vague one, which has no slots. A second serving
    avoids the first's text where it can.

    Args:
        bank: The bank.
        truth: The market.
        columns: The market's columns.
        return_column: The panel's return column.
        unit: What `{window}` counts: "days" on daily bars, else "periods".
        seed: The task's dataset seed.
        split: One of `SPLITS`.
        serving: Which serving of the market this is on eval: 0 or 1.
        level: One of `LEVELS`, or None to draw one.

    Returns:
        The served brief.
    """
    first = (
        serve(bank, truth, columns, return_column, unit, seed, split, 0, level)
        if serving
        else None
    )

    def u(what: str) -> float:
        return _uniform(what, seed, split, serving)

    # Mechanisms the split has texts for: all of them in the bank, but a
    # smaller one may lack some.
    known = [
        m
        for m in economic.MECHANISMS
        if any(b.mechanism == m and b.split == split for b in bank)
    ]
    rights = [m for m in known if right(truth, m)]
    wrongs = [m for m in known if not right(truth, m)]
    if split == "eval":
        wants_wrong = serving == 1
    else:
        wants_wrong = u("truth") < TRAIN_WRONG
    candidates = (wrongs if wants_wrong and wrongs else rights) or wrongs
    if first is not None:
        candidates = [m for m in candidates if m != first.brief.mechanism] or candidates
    mechanism = _choice(u("mechanism"), candidates)
    level = level or _choice(u("level"), LEVELS)
    have = set(columns)
    own = [b for b in bank if b.split == split and b.mechanism == mechanism]
    texts = [b for b in own if b.level == level and _fillable(b, have)] or [
        b for b in own if b.level == "vague"
    ]
    if first is not None:
        texts = [b for b in texts if b.id != first.brief.id] or texts
    brief = _choice(u("text"), sorted(texts, key=lambda b: b.id))
    values = {
        name: _choice(u(f"slot:{name}"), sorted(set(SLOTS[name]) & have))
        for name in slots(brief.text)
        if name in SLOTS and SLOTS[name]
    }
    # Not the drawn half-life: a reversed news gap's comes from a faster
    # range, which would give the idea's truth away.
    half_life = economic.usual_half_life(truth, mechanism)
    window = max(1, round(half_life * 2 ** (2 * u("window") - 1)))
    values |= {"return_column": return_column, WINDOW: f"{window} {unit}"}
    return Served(
        brief,
        fill(brief.text, values),
        right(truth, mechanism),
        idea_share(truth, mechanism),
    )
