"""Writes and checks the brief bank of the economic market (design, "Briefs").

One model writes candidate briefs for every cell (mechanism, level, form,
condition); `build` applies the bank's code checks (`briefs.problems`), asks
a second model to name each text's mechanism and direction, drops
near-duplicates, splits the rest into train and eval, and writes the bank and
a sample for the owner's review. Models are entries of `runs/models.toml`; each
entry's `api_key_var` names the environment variable holding its key.

Usage (the owner; the writer and the checker are different models):
    uv run python scripts/write_briefs.py write --writer NAME [--per-request 6]
        [--rounds 1] [--cells MECHANISM:LEVEL ...]
        [--out outputs/briefs/candidates.jsonl]
    uv run python scripts/write_briefs.py build --checker NAME
        [--candidates outputs/briefs/candidates.jsonl]
        [--bank environments/quant_research/briefs.jsonl]
        [--review results/briefs/review.md]
        [--rejects outputs/briefs/rejects.jsonl]
        [--labels outputs/briefs/labels.jsonl] [--target 20]

Candidates, the request log, labels and rejects stay under `outputs/` (not
committed); the bank and the review sample are committed. Both commands resume:
`write` skips requests already made and `build` reuses labels already paid for.
For the cells `build` reports below the target, rerun `write` with more rounds
and `--cells`, then `build`; a text keeps its split when the bank is rebuilt.
"""

import argparse
import dataclasses
import importlib.util
import itertools
import json
import os
import random
import re
import sys
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from pathlib import Path
from typing import Any

from quantenv.sources import briefs, economic

ROOT = Path(__file__).resolve().parent.parent

type Chat = Callable[[list[dict[str, str]]], str]

# Seconds to wait before each retry of a 429 or 5xx reply.
RETRY_WAITS = (2, 4, 8)

MECHANISM_NOTES = {
    "news": "Prices react slowly to news about a company's earnings: after analysts revise their forecasts or the company reports a surprise, the price keeps drifting the same way for weeks to months.",
    "value": "Cheap stocks, with high book value, earnings or cash flow relative to their price, earn more than expensive ones over the following months, as prices slowly move back toward fundamental value.",
    "reversal": "Short-term price moves driven by trading pressure rather than news partly reverse over the following days: last week's losers tend to bounce and its winners to give back some of their gains.",
    "factor_momentum": "Industries and size groups that have done well over recent months keep doing well: the returns of common factors persist, so stocks exposed to recently strong factors outperform.",
}
CONDITION_NOTES = {
    "low_attention": "The effect is strongest in names few investors follow.",
    "uncrowded": "The effect is strongest in names few funds hold or short.",
    "high_attention": "The effect is strongest in heavily traded, much-followed names.",
    "crowded": "The effect is strongest in names crowded with funds or heavily shorted.",
}
LEVEL_NOTES = {
    "vague": "A theme only: no data, no columns, no method.",
    "middle": "The mechanism and the kind of evidence to look at. It may name data through slots, but gives no lookback window and no formula.",
    "concrete": "An implementation: which data (through slots), the lookback as {window}, and how to combine, neutralise or scale.",
}
FORM_NOTES = {
    "pm_note": "a short note from a portfolio manager to a researcher",
    "abstract": "the abstract of an academic finance paper",
    "observation": "a market observation from a trader or strategist",
    "follow_up": 'a follow-up on an earlier attempt at the idea that "didn\'t work", saying what to try instead',
}

# The checker's answers: each mechanism in its own direction (+) or the
# opposite one (-), or neither.
LABELS = tuple(f"{m}{s}" for m in economic.MECHANISMS for s in "+-") + ("unclear",)
_LABEL_MEANINGS = {
    "news+": "prices underreact to company news and drift in its direction",
    "news-": "prices overreact to news and then reverse",
    "value+": "cheap stocks outperform expensive ones",
    "value-": "expensive stocks outperform cheap ones",
    "reversal+": "short-term moves reverse",
    "reversal-": "short-term moves continue",
    "factor_momentum+": "recently strong industries or factors keep outperforming",
    "factor_momentum-": "recently strong industries or factors underperform",
    "unclear": "none of these, or more than one",
}


def _retry_after(error: urllib.error.HTTPError) -> float:
    """The seconds a reply's Retry-After header asks for, or 0."""
    value = (error.headers or {}).get("Retry-After", "")
    return float(value) if value.replace(".", "", 1).isdigit() else 0.0


def chat_client(
    entry: dict[str, Any],
    timeout: float = 120.0,
    sleep: Callable[[float], None] = time.sleep,
) -> Chat:
    """A chat function over an OpenAI-compatible endpoint.

    Args:
        entry: A `runs/models.toml` entry: `model`, `base_url`, `api_key_var`
            and optionally `sampling`.
        timeout: Seconds to wait for each reply.
        sleep: Waits between retries; tests pass a recorder.

    Returns:
        A function from chat messages to the reply's text ("" for null
        content). It retries HTTP 429 and 5xx replies, network errors and
        timeouts after each of `RETRY_WAITS` seconds (longer if the server's
        Retry-After asks), then raises.

    Raises:
        KeyError: Naming `api_key_var` if that variable is unset or empty.
    """
    var = entry["api_key_var"]
    key = os.environ.get(var, "").strip()
    if not key:
        raise KeyError(f"{var} is not set, or is empty")
    url = entry["base_url"].rstrip("/") + "/chat/completions"

    def chat(messages: list[dict[str, str]]) -> str:
        body = {"model": entry["model"], "messages": messages}
        body |= entry.get("sampling", {})
        request = urllib.request.Request(
            url,
            data=json.dumps(body).encode(),
            headers={
                "Authorization": f"Bearer {key}",
                "Content-Type": "application/json",
            },
        )

        def send() -> str:
            with urllib.request.urlopen(request, timeout=timeout) as reply:
                # A refusal or a reasoning-only reply has null content.
                return json.load(reply)["choices"][0]["message"]["content"] or ""

        for wait in RETRY_WAITS:
            try:
                return send()
            except urllib.error.HTTPError as error:
                if not (error.code == 429 or error.code >= 500):
                    raise
                sleep(max(wait, _retry_after(error)))
            except (urllib.error.URLError, TimeoutError):
                sleep(wait)
        return send()

    return chat


def writer_messages(
    mechanism: str, level: str, form: str, condition: str | None, n: int
) -> list[dict[str, str]]:
    """The writer's prompt for one cell.

    Args:
        mechanism: One of `economic.MECHANISMS`.
        level: One of `briefs.LEVELS`.
        form: One of `briefs.FORMS`.
        condition: One of `briefs.CONDITIONS[mechanism]`, or None.
        n: How many texts to ask for.

    Returns:
        A system and a user message.
    """
    slot_list = ", ".join("{" + name + "}" for name in briefs.allowed_slots(mechanism))
    rules = (
        "You write research ideas for an equity researcher. Each idea is 1 to 4"
        " sentences, at most 80 words. Refer to data only through these slots,"
        f" written with braces: {slot_list}; and {{{briefs.WINDOW}}} for a"
        " lookback, in concrete ideas only. Never write a dataset column name or"
        " a number of days, weeks or months. Vary the wording, openings and"
        " examples from idea to idea. Answer with a JSON array of strings and"
        " nothing else."
    )
    cell = [
        f"Write {n} ideas, each as {FORM_NOTES[form]}.",
        f"The idea: {MECHANISM_NOTES[mechanism]}",
    ]
    if condition is not None:
        cell.append(CONDITION_NOTES[condition])
    cell.append(f"Level of detail: {LEVEL_NOTES[level]}")
    return [
        {"role": "system", "content": rules},
        {"role": "user", "content": "\n".join(cell)},
    ]


def parse_texts(reply: str) -> list[str]:
    """The texts of a writer's reply.

    Args:
        reply: The reply; a JSON array of strings, possibly fenced, among
            prose or after a thinking block.

    Returns:
        The non-empty strings, stripped, of the last array outside a thinking
        block that holds any; empty if there is none.
    """
    reply = _THINKING.sub("", reply)
    found: list[str] = []
    start = reply.find("[")
    while start != -1:
        try:
            items, _ = json.JSONDecoder().raw_decode(reply, start)
        except json.JSONDecodeError:
            items = None
        if isinstance(items, list):
            texts = [t.strip() for t in items if isinstance(t, str) and t.strip()]
            found = texts or found
        start = reply.find("[", start + 1)
    return found


def checker_messages(text: str) -> list[dict[str, str]]:
    """The checker's prompt for one text (spec, check 1).

    Args:
        text: A brief's text, with slots.

    Returns:
        One user message.
    """
    labels = "\n".join(f"{label}: {_LABEL_MEANINGS[label]}" for label in LABELS)
    content = (
        "Read this research idea. Which return mechanism does it propose, and in"
        " which direction? Answer with exactly one label.\n"
        f"{labels}\n\nThe idea:\n{briefs.example_fill(text)}"
    )
    return [{"role": "user", "content": content}]


_THINKING = re.compile(r"<think>.*?</think>", re.DOTALL)
_LABEL = re.compile(
    "|".join(
        rf"(?<![A-Za-z_]){re.escape(label)}(?![A-Za-z_+-])"
        for label in sorted(LABELS, key=len, reverse=True)
    )
)


def parse_label(reply: str) -> str:
    """The checker's label.

    Args:
        reply: The checker's reply.

    Returns:
        The last label of `LABELS` in the reply outside a thinking block, so
        "not value+, but value-" reads as value-; "unclear" if there is none.
    """
    found = _LABEL.findall(_THINKING.sub("", reply))
    return found[-1] if found else "unclear"


def _cells() -> list[tuple[str, str, str, str | None]]:
    """Every (mechanism, level, form, condition) the writer is asked for."""
    return [
        (m, level, form, condition)
        for m in economic.MECHANISMS
        for level in briefs.LEVELS
        for form in briefs.FORMS
        for condition in (None, *briefs.CONDITIONS[m])
    ]


def write(
    chat: Chat,
    path: Path,
    per_request: int,
    rounds: int,
    cells: set[tuple[str, str]] | None = None,
) -> int:
    """Asks the writer for candidates, appending them after every request.

    Each finished request is logged next to `path`, so a rerun asks only for
    what is still missing: more rounds add requests, they never repeat one.

    Args:
        chat: The writer.
        path: The candidates file (JSON Lines), appended to.
        per_request: Texts asked for per request.
        rounds: Requests per cell, counting those already made.
        cells: The (mechanism, level) pairs to ask for; every pair if None.

    Returns:
        The number of candidates appended.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    log = path.with_name(path.stem + ".requests.jsonl")
    done = (
        {tuple(json.loads(row)) for row in log.read_text(encoding="utf-8").splitlines()}
        if log.exists()
        else set()
    )
    appended = 0
    for r, (m, level, form, condition) in itertools.product(range(rounds), _cells()):
        request = (m, level, form, condition, r)
        if request in done or (cells is not None and (m, level) not in cells):
            continue
        texts = parse_texts(
            chat(writer_messages(m, level, form, condition, per_request))
        )
        if not texts:
            print(
                f"no texts parsed for {m} {level} {form} {condition}", file=sys.stderr
            )
        rows = [
            briefs.Brief(briefs.brief_id(t), m, level, form, condition, t, "")
            for t in texts
        ]
        with path.open("a", encoding="utf-8", newline="\n") as f:
            f.writelines(json.dumps(dataclasses.asdict(b)) + "\n" for b in rows)
        with log.open("a", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps(request) + "\n")
        appended += len(rows)
    return appended


def _review(bank: tuple[briefs.Brief, ...], sample: int, seed: int) -> str:
    """The owner's review sample (spec, check 3), as markdown."""
    rng = random.Random(seed)
    lines = ["# Brief bank: review sample", ""]
    for m, level in itertools.product(economic.MECHANISMS, briefs.LEVELS):
        cell = [b for b in bank if (b.mechanism, b.level) == (m, level)]
        lines += [f"## {m}, {level}", ""]
        for b in rng.sample(cell, min(sample, len(cell))):
            lines.append(
                f"- {b.form}, condition {b.condition}, {b.split} (`{b.id}`):"
                f" {briefs.example_fill(b.text)}"
            )
        lines.append("")
    return "\n".join(lines)


def build(
    candidates: Path,
    chat: Chat,
    bank: Path,
    review: Path,
    rejects: Path,
    labels: Path,
    checker: str,
    sample: int = 3,
    seed: int = 0,
) -> dict[tuple[str, str], tuple[int, int]]:
    """Checks the candidates and writes the bank.

    Args:
        candidates: The candidates file.
        chat: The checker.
        bank: The bank to write.
        review: The owner's review sample to write (markdown).
        rejects: The rejected texts and their reasons to write (JSON Lines).
        labels: The checker's labels (JSON Lines), appended after every call
            and reused on a rebuild, so no text is paid for twice.
        checker: The checker's name; a label is reused only for the same one.
        sample: Texts per (mechanism, level) in the review sample.
        seed: Seed of the review sample.

    Returns:
        (train, eval) counts for every (mechanism, level).
    """
    unique: dict[str, briefs.Brief] = {}
    for b in briefs.load(candidates, candidates=True):
        unique.setdefault(b.id, b)
    paid = {}
    if labels.exists():
        for row in labels.read_text(encoding="utf-8").splitlines():
            record = json.loads(row)
            paid[record["id"], record["checker"]] = record["label"]
    labels.parent.mkdir(parents=True, exist_ok=True)
    dropped: list[tuple[briefs.Brief, str]] = []
    checked = []
    for b in unique.values():
        if found := briefs.problems(b):
            dropped.append((b, "; ".join(found)))
            continue
        if (b.id, checker) not in paid:
            label = parse_label(chat(checker_messages(b.text)))
            paid[b.id, checker] = label
            with labels.open("a", encoding="utf-8", newline="\n") as f:
                record = {"id": b.id, "checker": checker, "label": label}
                f.write(json.dumps(record) + "\n")
        if (label := paid[b.id, checker]) != f"{b.mechanism}+":
            dropped.append((b, f"checker read {label}"))
        else:
            checked.append(b)
    accepted = []
    for m, level in itertools.product(economic.MECHANISMS, briefs.LEVELS):
        cell = [b for b in checked if (b.mechanism, b.level) == (m, level)]
        twins = briefs.near_duplicates([b.text for b in cell])
        dropped += [(cell[i], "near-duplicate") for i in sorted(twins)]
        accepted += [b for i, b in enumerate(cell) if i not in twins]
    split = briefs.assign_split(accepted)
    for path in (bank, review, rejects):
        path.parent.mkdir(parents=True, exist_ok=True)
    briefs.dump(split, bank)
    review.write_text(_review(split, sample, seed), encoding="utf-8", newline="\n")
    rejects.write_text(
        "".join(
            json.dumps({"id": b.id, "text": b.text, "reason": reason}) + "\n"
            for b, reason in dropped
        ),
        encoding="utf-8",
        newline="\n",
    )
    return {
        (m, level): tuple(
            sum((b.mechanism, b.level, b.split) == (m, level, s) for b in split)
            for s in briefs.SPLITS
        )
        for m, level in itertools.product(economic.MECHANISMS, briefs.LEVELS)
    }


def _registry_entry(name: str) -> dict[str, Any]:
    """An entry of `runs/models.toml`, read with `run_models.load_models`."""
    spec = importlib.util.spec_from_file_location(
        "run_models", Path(__file__).with_name("run_models.py")
    )
    run_models = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(run_models)
    return run_models.load_models()[name]


def main() -> None:
    """Runs `write` or `build` from the command line."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    w = commands.add_parser("write", help="ask the writer for candidates")
    w.add_argument("--writer", required=True, help="a runs/models.toml entry")
    w.add_argument("--per-request", type=int, default=6)
    w.add_argument("--rounds", type=int, default=1)
    w.add_argument(
        "--cells",
        nargs="+",
        metavar="MECHANISM:LEVEL",
        help="ask only for these (mechanism, level) pairs, e.g. value:vague",
    )
    w.add_argument("--out", type=Path, default=ROOT / "outputs/briefs/candidates.jsonl")
    b = commands.add_parser("build", help="check the candidates, write the bank")
    b.add_argument("--checker", required=True, help="a runs/models.toml entry")
    b.add_argument(
        "--candidates", type=Path, default=ROOT / "outputs/briefs/candidates.jsonl"
    )
    b.add_argument(
        "--bank", type=Path, default=ROOT / "environments/quant_research/briefs.jsonl"
    )
    b.add_argument("--review", type=Path, default=ROOT / "results/briefs/review.md")
    b.add_argument(
        "--rejects", type=Path, default=ROOT / "outputs/briefs/rejects.jsonl"
    )
    b.add_argument("--labels", type=Path, default=ROOT / "outputs/briefs/labels.jsonl")
    b.add_argument("--target", type=int, default=20)
    args = parser.parse_args()
    if args.command == "write":
        cells = {tuple(c.split(":")) for c in args.cells} if args.cells else None
        chat = chat_client(_registry_entry(args.writer))
        appended = write(chat, args.out, args.per_request, args.rounds, cells)
        print(f"appended {appended}")
        return
    chat = chat_client(_registry_entry(args.checker))
    counts = build(
        args.candidates,
        chat,
        args.bank,
        args.review,
        args.rejects,
        args.labels,
        args.checker,
    )
    short = []
    for (m, level), (n_train, n_eval) in counts.items():
        print(f"{m:16} {level:9} train {n_train:4} eval {n_eval:4}")
        if n_train + n_eval < args.target:
            short.append(f"{m} {level}")
    if short:
        print(f"below {args.target}: {', '.join(short)}")
        sys.exit(1)


if __name__ == "__main__":
    main()
