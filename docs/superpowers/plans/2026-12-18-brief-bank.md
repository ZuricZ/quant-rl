# Brief Bank Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build the offline brief bank of the economic market: research ideas
written by one model, checked by code and a second model, deduplicated, split
into train and eval, and stored as a committed data file both tasksets can read.

**Architecture:** `quantenv/sources/briefs.py` holds the bank's format and
every deterministic rule: the record, the slots, filling, the text checks,
near-duplicates, the split, load and dump. `scripts/write_briefs.py` holds
everything that calls a model: the prompts, an OpenAI-compatible client over
`urllib` (no new dependency), and two commands, `write` (candidates) and
`build` (checks, split, bank, review sample). Models are named from
`runs/models.toml`, so the writer and checker stay configurable. Tests use fake
chat functions and make no paid call; the paid run is the owner's.

**Tech Stack:** Python 3.12, polars only where frames are involved (none here:
the bank is a few hundred short texts, held as dataclasses), `urllib`,
`json`, `hashlib`, pytest.

**Spec:** `docs/superpowers/specs/2026-12-14-economic-market-design.md`,
section "Briefs" > "The bank (offline, once)" (item 2 of "Order of work").
Background: `docs/Quant research eval build spec.md`, Decision 37.

## Global Constraints

- Follow `CLAUDE.md`: Google docstrings; no `from __future__ import annotations`;
  no `math.nan`; Python 3.12 annotations (`X | None`, `type Name = ...`,
  `collections.abc`); `uvx ruff check --select UP` reports nothing; no dead code.
- Simulator knowledge stays in `quantenv/sources/`; `quantenv/` outside it is not
  touched.
- No new runtime dependency. The model client uses `urllib.request`.
- A brief is about one mechanism of `economic.MECHANISMS` ("news", "value",
  "reversal", "factor_momentum"), in its own direction. Attention and crowding
  appear only as conditions, never as a brief's mechanism.
- Levels: "vague", "middle", "concrete". Forms: "pm_note", "abstract",
  "observation", "follow_up".
- Texts never hardcode a column: data is named only through slots
  (`{revision_column}` and the rest of `SLOTS`, Task 1); a concrete brief's
  lookback is the slot `{window}`, filled at task time within a factor of two of
  the mechanism's half-life.
- Checks before a text is accepted (spec): (1) a second model names the
  mechanism and direction from a fixed list, and a miss rejects it; (2) vague and
  middle texts must not name a column slot together with a window or a formula;
  (3) the owner reviews a sample; (4) no near-duplicates.
- Target: at least 20 accepted texts per (mechanism, level).
- Split: each accepted text is train or eval, never both, and keeps its split
  when the bank is rebuilt with more texts.
- Storage: `environments/quant_research/briefs.jsonl`, committed, shipped in the
  wheel (spec, Decision 28).
- Tests make no network call. The writer and checker run only from the owner's
  command, with the key in the registry entry's `api_key_var`.
- Commit as the owner (`CLAUDE.md`, "Git"); no Claude attribution in messages.

## Review Focus

1. A writer reply that is not a bare JSON array (fenced in ```json, prose
   around it, or fewer texts than asked) must yield the texts it holds, or none,
   and never stop the run (Task 3, `test_parse_texts_*`).
2. An HTTP 429 or 5xx, or a timeout, mid-run must not lose finished work:
   `write` appends after every request, so a rerun resumes, and the client
   retries 429 and 5xx up to 3 times with backoff (Task 3,
   `test_write_appends_per_request`, `test_client_retries_then_raises`).
3. Rebuilding the bank after more texts are written must not move a text
   between train and eval (Task 2, `test_split_is_stable_when_texts_are_added`).
4. A missing API key must fail before any request, naming the variable
   (Task 3, `test_client_names_missing_key`).
5. Braces that are not a known slot (`{signal}`, `{20}`) must reject a text,
   not reach a prompt unfilled at task time (Task 2,
   `test_unknown_slot_is_a_problem`; Task 1, `test_fill_names_missing_slot`).

---

### Task 1: The bank's format: record, slots, fill, load and dump

**Files:**
- Create: `quantenv/sources/briefs.py`
- Test: `tests/test_briefs.py`

**Interfaces:**
- Consumes: `economic.MECHANISMS`, `economic.CATALOGUE` (each column's
  `observes`), `economic.FIXED`.
- Produces (in `quantenv.sources.briefs`):
  - `LEVELS = ("vague", "middle", "concrete")`
  - `FORMS = ("pm_note", "abstract", "observation", "follow_up")`
  - `CONDITIONS: dict[str, tuple[str, ...]]` = news: ("low_attention",
    "uncrowded"); reversal: ("high_attention", "crowded"); value: ();
    factor_momentum: (). The economically sensible condition per mechanism:
    attention slows news's closing and scales flow pressure; crowding speeds
    news and scales flow (design, Mechanisms 5 and 6).
  - `SLOTS: dict[str, tuple[str, ...]]`, the column slots and the catalogue
    columns each may be filled with: "revision_column": ("analyst_revisions",);
    "surprise_column": news's event columns (`earnings_surprise`,
    `guidance_change`); "value_column": the value columns; "attention_column":
    the attention columns; "crowding_column": the crowding columns;
    "industry_column": ("industry",); "size_column": ("market_cap",);
    "return_column": () (the panel's return column, from its schema). Build the
    catalogue-backed ones from `economic.CATALOGUE` by `observes` and `form`,
    not by hand.
  - `WINDOW = "window"`, the lookback slot.
  - `SPLITS = ("train", "eval")`
  - `@dataclasses.dataclass(frozen=True) class Brief` with fields `id: str`,
    `mechanism: str`, `level: str`, `form: str`, `condition: str | None`,
    `text: str`, `split: str` (`""` for a candidate not yet split).
  - `brief_id(text: str) -> str`: first 12 hex digits of SHA-256 of
    `text.strip()` (UTF-8).
  - `slots(text: str) -> set[str]`: every `{name}` in the text, `name` matching
    `[A-Za-z0-9_]+`.
  - `fill(text: str, values: Mapping[str, str]) -> str`: replaces each slot;
    raises `KeyError` naming the first slot `values` lacks.
  - `example_fill(text: str) -> str`: `fill` with each column slot's first
    column, "ret" for `return_column`, "20" for `window`; for the checker and
    the owner's review.
  - `load(path: Path) -> tuple[Brief, ...]` and
    `dump(briefs: Iterable[Brief], path: Path) -> None`: JSON Lines, one object
    per brief with keys in field order; `dump` sorts by (mechanism, level, form,
    id) and writes "\n" line ends. `load` raises `ValueError` naming the line for
    an unknown mechanism, level, form, a condition not in
    `CONDITIONS[mechanism]`, a split not in `SPLITS`, or an `id` that is not
    `brief_id(text)`.

- [ ] **Step 1: Write the failing tests** in `tests/test_briefs.py`:

```python
from quantenv.sources import briefs, economic

def _brief(text="Revisions drift in {revision_column}.", **kw):
    fields = dict(mechanism="news", level="middle", form="pm_note",
                  condition=None, text=text, split="train")
    fields |= kw
    return briefs.Brief(id=briefs.brief_id(fields["text"]), **fields)

def test_slots_cover_the_catalogue_columns_by_role():
    assert briefs.SLOTS["value_column"] == ("book_to_price", "earnings_yield", "cashflow_yield")
    assert briefs.SLOTS["surprise_column"] == ("earnings_surprise", "guidance_change")
    assert briefs.SLOTS["attention_column"] == ("volume", "turnover", "news_count")
    assert briefs.SLOTS["crowding_column"] == ("short_interest", "inst_ownership_change")
    assert set(briefs.CONDITIONS) == set(economic.MECHANISMS)

def test_fill_replaces_every_slot():
    text = "Long {revision_column} over {window} days."
    assert briefs.slots(text) == {"revision_column", "window"}
    assert briefs.fill(text, {"revision_column": "analyst_revisions", "window": "40"}) \
        == "Long analyst_revisions over 40 days."

def test_fill_names_missing_slot():
    with pytest.raises(KeyError, match="window"):
        briefs.fill("over {window}", {})

def test_example_fill_reads_naturally():
    assert briefs.example_fill("{return_column} over {window}") == "ret over 20"

def test_dump_then_load_round_trips(tmp_path):
    bank = (_brief(), _brief("Cheap stocks win.", mechanism="value", level="vague", split="eval"))
    briefs.dump(bank, tmp_path / "b.jsonl")
    assert set(briefs.load(tmp_path / "b.jsonl")) == set(bank)

@pytest.mark.parametrize("bad", [
    {"mechanism": "attention"}, {"level": "precise"}, {"form": "tweet"},
    {"condition": "crowded"}, {"split": ""}, {"id": "000000000000"},
])
def test_load_rejects_a_bad_record(tmp_path, bad):
    record = dataclasses.asdict(_brief()) | bad   # news + "crowded" is not allowed
    (tmp_path / "b.jsonl").write_text(json.dumps(record) + "\n")
    with pytest.raises(ValueError, match="line 1"):
        briefs.load(tmp_path / "b.jsonl")
```

- [ ] **Step 2: Run** `uv run pytest tests/test_briefs.py -q`. Expected: FAIL
  (`briefs` has no attribute ...).
- [ ] **Step 3: Implement** the interfaces above in `quantenv/sources/briefs.py`,
  with a module docstring pointing at the design's "Briefs" section.
- [ ] **Step 4: Run** `uv run pytest tests/test_briefs.py -q` and
  `uvx ruff check --select UP quantenv tests`. Expected: all pass, ruff clean.
- [ ] **Step 5: Commit** `git add quantenv/sources/briefs.py tests/test_briefs.py`,
  `git commit -m "Brief bank: record, slots and storage"`.

### Task 2: Deterministic checks, near-duplicates and the split

**Files:**
- Modify: `quantenv/sources/briefs.py`
- Test: `tests/test_briefs.py`

**Interfaces:**
- Consumes: Task 1's `Brief`, `slots`, `SLOTS`, `WINDOW`, `CONDITIONS`,
  `LEVELS`.
- Produces:
  - `problems(brief: Brief) -> list[str]`: the reasons a candidate fails the
    code checks, empty when it passes. One reason string per rule, in this
    order:
    1. "unknown slot {name}" for each slot not in `SLOTS` and not `WINDOW`;
    2. "names column {c}" for any `economic.CATALOGUE` column name appearing as
       a whole word outside a slot;
    3. "literal window" when the text has a number followed by a time unit
       (regex `\b\d+\s*-?\s*(day|week|month|year|period|bar)s?\b`, case
       insensitive): windows go through `{window}`;
    4. "vague with a slot" for a vague text with any slot;
    5. "gives away" for a middle text with a column slot (any slot but
       `WINDOW`) together with `{window}` or a formula token. Formula tokens,
       case insensitive: any of the characters `=`, `*`, `/`, `^`; ` + ` with
       spaces around it; and the words "z-score", "zscore", "rank(", "log(", "ema(", "mean(", "std(",
       "regress", "residualis", "residualiz" (spec check 2);
    6. "concrete without a slot" for a concrete text with no column slot;
    7. "condition not allowed" when `condition` is not None and not in
       `CONDITIONS[mechanism]`.
  - `near_duplicates(texts: Sequence[str], threshold: float = 0.5) -> set[int]`:
    the indices of texts whose word-3-gram Jaccard similarity with an earlier
    text is at least `threshold` (lower-cased, punctuation stripped, slots kept
    as words). The earlier one stays.
  - `assign_split(briefs: Iterable[Brief], eval_share: float = 0.25) -> tuple[Brief, ...]`:
    each brief's `split` is "eval" when `int(sha256(b"split:" + id), 16) / 16**64 < eval_share`,
    else "train". It depends on the brief alone, so adding texts never moves
    one (Review Focus 3).

- [ ] **Step 1: Write the failing tests:**

```python
def test_a_clean_concrete_brief_passes():
    b = _brief("Long stocks with rising {revision_column} over {window} days, industry-neutral by {industry_column}.",
               level="concrete")
    assert briefs.problems(b) == []

def test_unknown_slot_is_a_problem():
    assert "unknown slot signal" in briefs.problems(_brief("Buy {signal}."))

def test_a_raw_column_name_is_a_problem():
    assert "names column book_to_price" in briefs.problems(_brief("Sort on book_to_price.", mechanism="value"))

def test_a_literal_window_is_a_problem():
    assert "literal window" in briefs.problems(_brief("Revisions over the last 20-day stretch drift."))

def test_vague_takes_no_slot():
    assert "vague with a slot" in briefs.problems(_brief("News drifts in {revision_column}.", level="vague"))

@pytest.mark.parametrize("text", [
    "Rank {revision_column} over {window}.",
    "Use the z-score of {value_column}.",
    "Take {value_column} / {size_column}.",
])
def test_middle_must_not_give_away_a_method(text):
    assert "gives away" in briefs.problems(_brief(text))

def test_middle_may_name_evidence_without_a_method():
    assert briefs.problems(_brief("Upward {revision_column} tends to keep paying, mostly where {attention_column} is thin.")) == []

def test_concrete_needs_a_column():
    assert "concrete without a slot" in briefs.problems(_brief("Buy the news.", level="concrete"))

def test_value_takes_no_condition():
    assert "condition not allowed" in briefs.problems(_brief("Cheap wins.", mechanism="value", condition="crowded"))

def test_near_duplicates_keep_the_first():
    texts = ["Analysts revise and prices follow slowly for weeks.",
             "Analysts revise and prices follow slowly for months.",
             "Cheap stocks beat expensive ones."]
    assert briefs.near_duplicates(texts) == {1}

def test_split_is_stable_when_texts_are_added():
    first = [_brief(f"Text number {i} about drift.", split="") for i in range(40)]
    more = [_brief(f"Another text {i} about drift.", split="") for i in range(40)]
    before = {b.id: b.split for b in briefs.assign_split(first)}
    after = {b.id: b.split for b in briefs.assign_split(first + more)}
    assert all(after[i] == s for i, s in before.items())
    assert {"train", "eval"} <= set(before.values())
```

- [ ] **Step 2: Run** `uv run pytest tests/test_briefs.py -q`. Expected: the new
  tests FAIL.
- [ ] **Step 3: Implement** `problems`, `near_duplicates` and `assign_split` in
  `quantenv/sources/briefs.py`. Column names are matched with `\b` word
  boundaries after removing slots, so `{value_column}` never counts as a name.
- [ ] **Step 4: Run** `uv run pytest tests/test_briefs.py -q` and ruff UP.
  Expected: all pass.
- [ ] **Step 5: Commit** `git commit -m "Brief bank: text checks, near-duplicates, stable split"`.

### Task 3: The writer and checker script

**Files:**
- Create: `scripts/write_briefs.py`
- Test: `tests/test_briefs.py` (loads the script with the
  `importlib.util.spec_from_file_location` helper `tests/test_realism.py` uses)

**Interfaces:**
- Consumes: Tasks 1 and 2; `runs/models.toml` entries (`model`, `base_url`,
  `api_key_var`, optional `sampling`), read with `tomllib` as
  `scripts/run_models.py`'s `load_models` does (import it from that script's
  path, do not copy it).
- Produces (in `scripts/write_briefs.py`):
  - `type Chat = Callable[[list[dict[str, str]]], str]`
  - `chat_client(entry: dict[str, Any], timeout: float = 120.0) -> Chat`: POSTs
    `{base_url}/chat/completions` with `model`, `messages` and the entry's
    `sampling`, returns `choices[0].message.content`. Reads
    `os.environ[entry["api_key_var"]]` when the client is made and raises
    `KeyError` naming the variable if unset (Review Focus 4). Retries HTTP 429
    and 5xx up to 3 times, sleeping 2, 4, 8 seconds (the sleep function is a
    parameter, `sleep: Callable[[float], None] = time.sleep`, so tests pass a
    no-op); other errors and the 4th failure raise.
  - `MECHANISM_NOTES`, `CONDITION_NOTES`, `LEVEL_NOTES`, `FORM_NOTES`:
    `dict[str, str]`, exact copy below.
  - `writer_messages(mechanism: str, level: str, form: str, condition: str | None, n: int) -> list[dict[str, str]]`:
    a system message with the rules below and a user message with the notes
    for this cell, asking for a JSON array of `n` strings.
  - `parse_texts(reply: str) -> list[str]`: the first JSON array in the reply
    (fences and prose around it allowed); its string items, stripped, empty
    ones dropped; `[]` when there is no parseable array (Review Focus 1).
  - `LABELS = tuple(f"{m}{s}" for m in economic.MECHANISMS for s in "+-") + ("unclear",)`
  - `checker_messages(text: str) -> list[dict[str, str]]`: the checker prompt
    below, with `briefs.example_fill(text)`.
  - `parse_label(reply: str) -> str`: the first label of `LABELS` found in the
    reply as a whole token, longest first (so "factor_momentum+" is not read as
    something shorter); "unclear" if none.
  - `write(chat: Chat, path: Path, per_request: int, rounds: int) -> int`: for
    each round and each cell (mechanism, level, form, condition in
    `(None, *CONDITIONS[mechanism])`), one request; appends each parsed text as
    a candidate `Brief` (split "") to `path` (JSON Lines, one write per request,
    flushed) before the next request (Review Focus 2). Returns the number
    appended.
  - `build(candidates: Path, chat: Chat, bank: Path, review: Path, rejects: Path, target: int = 20, sample: int = 3, seed: int = 0) -> dict[tuple[str, str], tuple[int, int]]`:
    1. reads candidates, keeps the first of each `id`;
    2. drops those with `problems`, recording each reason;
    3. asks the checker; drops a label other than `f"{mechanism}+"` (spec
       check 1), recording the label;
    4. within each (mechanism, level), drops `near_duplicates` (spec check 4);
    5. `assign_split`, then `dump` to `bank`; writes `rejects` (JSON Lines:
       `id`, `text`, `reason`);
    6. writes `review` (markdown): `sample` briefs per (mechanism, level), drawn
       with `random.Random(seed)`, each with its cell, form, condition, split
       and `example_fill(text)` (spec check 3, the owner's);
    7. returns `{(mechanism, level): (n_train, n_eval)}` for every cell,
       including empty ones.
  - CLI (`argparse`, subcommands):
    `write --writer NAME [--per-request 6] [--rounds 1] [--out outputs/briefs/candidates.jsonl]`;
    `build --checker NAME [--candidates outputs/briefs/candidates.jsonl] [--bank environments/quant_research/briefs.jsonl] [--review results/briefs/review.md] [--rejects outputs/briefs/rejects.jsonl] [--target 20]`.
    `build` prints the per-cell counts and every cell below `--target`
    (train + eval), and exits 1 if any is below.

Exact copy for the prompts:

```python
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
    "follow_up": "a follow-up on an earlier attempt at the idea that \"didn't work\", saying what to try instead",
}
```

Writer system rules (one message, in this order): write research ideas for an
equity researcher; 1 to 4 sentences, at most 80 words each; refer to data only
through these slots, written with braces: the `SLOTS` names, and `{window}` for
a lookback in concrete texts only; never write a dataset column name or a
number of days, weeks or months; vary the wording, openings and examples from
text to text; answer with a JSON array of strings and nothing else.

Checker prompt (user message): "Read this research idea. Which return
mechanism does it propose, and in which direction? Answer with exactly one
label." followed by one line per label with its meaning: news+ prices
underreact to company news and drift in its direction; news- prices overreact
to news and then reverse; value+ cheap stocks outperform expensive ones;
value- expensive stocks outperform cheap ones; reversal+ short-term moves
reverse; reversal- short-term moves continue; factor_momentum+ recently strong
industries or factors keep outperforming; factor_momentum- recently strong
industries or factors underperform; unclear none of these, or more than one.
Then the filled text.

- [ ] **Step 1: Write the failing tests** (a fake chat is a function over the
  messages):

```python
write_briefs = _script("write_briefs")

def test_parse_texts_reads_a_fenced_array():
    assert write_briefs.parse_texts('Here:\n```json\n["a", " b ", ""]\n```') == ["a", "b"]

def test_parse_texts_returns_nothing_for_prose():
    assert write_briefs.parse_texts("Sorry, I can't.") == []

def test_parse_label_prefers_the_longest():
    assert write_briefs.parse_label("Label: factor_momentum+") == "factor_momentum+"
    assert write_briefs.parse_label("I think value-.") == "value-"
    assert write_briefs.parse_label("no idea") == "unclear"

def test_writer_prompt_lists_slots_and_cell():
    msgs = write_briefs.writer_messages("news", "middle", "pm_note", "low_attention", 5)
    text = "\n".join(m["content"] for m in msgs)
    assert "{revision_column}" in text and "few investors follow" in text and "5" in text

def test_write_appends_per_request(tmp_path):
    calls = []
    def chat(messages):
        calls.append(messages)
        if len(calls) == 3:
            raise TimeoutError
        return json.dumps([f"Idea {len(calls)} about drift."])
    with pytest.raises(TimeoutError):
        write_briefs.write(chat, tmp_path / "c.jsonl", per_request=1, rounds=1)
    assert len((tmp_path / "c.jsonl").read_text().splitlines()) == 2

def test_build_checks_splits_and_reports(tmp_path):
    good = "Upward {revision_column} keeps paying for a while."
    rows = [("news", "middle", good), ("news", "middle", good),          # exact duplicate
            ("news", "middle", "Rank {revision_column} over {window}."),  # gives away
            ("value", "vague", "Cheap stocks beat dear ones over time."),  # checker says value-
            ]
    cand = tmp_path / "c.jsonl"
    briefs.dump([briefs.Brief(briefs.brief_id(t), m, l, "pm_note", None, t, "") for m, l, t in rows], cand)
    chat = lambda messages: "value-" if "Cheap" in messages[-1]["content"] else "news+"
    counts = write_briefs.build(cand, chat, tmp_path / "bank.jsonl", tmp_path / "review.md",
                                tmp_path / "rejects.jsonl", target=1)
    bank = briefs.load(tmp_path / "bank.jsonl")
    assert [b.text for b in bank] == [good]
    assert sum(counts[("news", "middle")]) == 1 and counts[("value", "vague")] == (0, 0)
    reasons = [json.loads(l)["reason"] for l in (tmp_path / "rejects.jsonl").read_text().splitlines()]
    assert "gives away" in reasons[0] or "gives away" in reasons[1]
    assert any("value-" in r for r in reasons)
    assert "keeps paying" in (tmp_path / "review.md").read_text()

def test_client_names_missing_key(monkeypatch):
    monkeypatch.delenv("BRIEF_TEST_KEY", raising=False)
    with pytest.raises(KeyError, match="BRIEF_TEST_KEY"):
        write_briefs.chat_client({"model": "m", "base_url": "http://x/v1", "api_key_var": "BRIEF_TEST_KEY"})

def test_client_retries_then_raises(monkeypatch):
    # urlopen replaced by a stub raising HTTPError 429 four times: 4 attempts, 3 sleeps, then raise.
    ...
```

  The last test's body: monkeypatch `write_briefs.urllib.request.urlopen` with
  a stub that counts calls and raises
  `urllib.error.HTTPError(url, 429, "busy", {}, None)`; build the client with a
  set key and `sleep=sleeps.append`; assert the call raises `HTTPError`, the stub
  ran 4 times and `sleeps == [2, 4, 8]`.

- [ ] **Step 2: Run** `uv run pytest tests/test_briefs.py -q`. Expected: the new
  tests FAIL.
- [ ] **Step 3: Implement** `scripts/write_briefs.py` with a module docstring
  giving the owner's two commands and where each file goes (candidates and
  rejects under `outputs/briefs/`, not committed; the bank and
  `results/briefs/review.md` committed).
- [ ] **Step 4: Run** `uv run pytest tests/test_briefs.py -q` and ruff UP.
  Expected: all pass; `grep -n "urlopen" tests/test_briefs.py` shows only the
  stub, so no test reaches the network.
- [ ] **Step 5: Commit** `git commit -m "Brief bank: writer and checker script"`.

### Task 4: Ship the bank, its test, and the decision

**Files:**
- Modify: `tests/test_briefs.py`, `tests/test_packaging.py` (only if its
  package-content assertion needs the data file named), `pyproject.toml` (only
  if the wheel drops `*.jsonl`; hatch includes non-Python files inside listed
  packages by default)
- Modify: `docs/Quant research eval build spec.md` (new Decision 38),
  `docs/superpowers/specs/2026-12-14-economic-market-design.md` ("As built"
  note under "The bank"), `README.md` (one line under the economic market if it
  lists its parts)
- Create: `results/briefs/README.md` (the owner's run: commands, models used,
  date, counts; filled when the run is made)

**Interfaces:**
- Consumes: everything above.
- Produces: `BANK = Path(...)/"environments"/"quant_research"/"briefs.jsonl"`
  in the tests; Decision 38's text, which item 3 (tasks) will cite.

- [ ] **Step 1: Write the bank test**, skipped while the file is absent (as
  `test_realism_ranges_hold_on_a_default_market` was):

```python
BANK = Path(__file__).parent.parent / "environments" / "quant_research" / "briefs.jsonl"

@pytest.mark.skipif(not BANK.exists(), reason="environments/quant_research/briefs.jsonl comes from scripts/write_briefs.py, run by the owner")
def test_the_bank_meets_its_targets():
    bank = briefs.load(BANK)
    assert all(briefs.problems(b) == [] for b in bank)
    assert not briefs.near_duplicates([b.text for b in bank])
    for m in economic.MECHANISMS:
        for level in briefs.LEVELS:
            cell = [b for b in bank if (b.mechanism, b.level) == (m, level)]
            assert len(cell) >= 20, (m, level)
            assert {b.split for b in cell} == {"train", "eval"}, (m, level)
    assert list(bank) == list(briefs.assign_split(bank))   # splits as the rule gives
```

  (`near_duplicates` over the whole bank is stricter than per cell; if it fires
  across cells on a real bank, restrict the assertion to each cell, as `build`
  does, and say so in the test.)

- [ ] **Step 2: Packaging.** Put a throwaway one-line
  `environments/quant_research/briefs.jsonl` in place, run
  `uv build --wheel --out-dir <tmp>` and list the wheel: it must hold
  `quant_research/briefs.jsonl`. Delete the throwaway file before committing. If it is
  missing, add it with `[tool.hatch.build.targets.wheel.force-include]` and add
  an assertion to `tests/test_packaging.py`.
- [ ] **Step 3: Write Decision 38** in the build spec ("The brief bank"),
  dated, citing the design and this plan: what a brief is, levels, forms,
  conditions per mechanism, the slots and `{window}`, the four checks as built
  (the code checks of `briefs.problems`; the checker's 9 labels; owner review of
  `results/briefs/review.md`; word-3-gram Jaccard 0.5), the stable hash split
  (eval share 0.25), storage, the owner's commands, and that the bank file is
  pending the owner's paid run. Add the "As built" note to the design's "The
  bank" section with the same facts in two or three sentences. Write
  `results/briefs/README.md` with the two commands and placeholders only for
  what the run will record (models, date, counts) — no invented numbers.
- [ ] **Step 4: Run** the CI set on the touched tests:
  `uv run pytest tests/test_briefs.py tests/test_docs.py tests/test_spec.py -q`
  (the docs and spec tests check cross-references) and ruff UP. Expected: pass,
  the bank test skipped.
- [ ] **Step 5: Commit** `git commit -m "Brief bank: bank test and Decision 38"`.

---

## After the plan (the owner)

```bash
uv run python scripts/write_briefs.py write --writer <registry name> --rounds 1
uv run python scripts/write_briefs.py build --checker <registry name>
```

Rerun `write` with more rounds for cells `build` reports below target, read
`results/briefs/review.md`, then commit the bank, the review and the filled
`results/briefs/README.md`. The writer and checker must be different models
(spec: "a second model").
