import dataclasses
import json

import pytest

from quantenv.sources import briefs, economic


def _brief(text="Revisions drift in {revision_column}.", **kw):
    fields = {
        "mechanism": "news",
        "level": "middle",
        "form": "pm_note",
        "condition": None,
        "text": text,
        "split": "train",
    }
    fields |= kw
    return briefs.Brief(id=briefs.brief_id(fields["text"]), **fields)


def test_slots_cover_the_catalogue_columns_by_role():
    assert briefs.SLOTS["value_column"] == (
        "book_to_price",
        "earnings_yield",
        "cashflow_yield",
    )
    assert briefs.SLOTS["surprise_column"] == ("earnings_surprise", "guidance_change")
    assert briefs.SLOTS["attention_column"] == ("volume", "turnover", "news_count")
    assert briefs.SLOTS["crowding_column"] == (
        "short_interest",
        "inst_ownership_change",
    )
    assert set(briefs.CONDITIONS) == set(economic.MECHANISMS)


def test_fill_replaces_every_slot():
    text = "Long {revision_column} over {window} days."
    assert briefs.slots(text) == {"revision_column", "window"}
    filled = briefs.fill(text, {"revision_column": "analyst_revisions", "window": "40"})
    assert filled == "Long analyst_revisions over 40 days."


def test_fill_names_missing_slot():
    with pytest.raises(KeyError, match="window"):
        briefs.fill("over {window}", {})


def test_example_fill_reads_naturally():
    assert briefs.example_fill("{return_column} over {window}") == "ret over 20"


def test_dump_then_load_round_trips(tmp_path):
    bank = (
        _brief(),
        _brief("Cheap stocks win.", mechanism="value", level="vague", split="eval"),
    )
    briefs.dump(bank, tmp_path / "b.jsonl")
    assert set(briefs.load(tmp_path / "b.jsonl")) == set(bank)


@pytest.mark.parametrize(
    "bad",
    [
        {"mechanism": "attention"},
        {"level": "precise"},
        {"form": "tweet"},
        {"condition": "crowded"},  # news takes low_attention or uncrowded only
        {"split": ""},
        {"id": "000000000000"},
    ],
)
def test_load_rejects_a_bad_record(tmp_path, bad):
    record = dataclasses.asdict(_brief()) | bad
    (tmp_path / "b.jsonl").write_text(json.dumps(record) + "\n")
    with pytest.raises(ValueError, match="line 1"):
        briefs.load(tmp_path / "b.jsonl")


def test_a_clean_concrete_brief_passes():
    b = _brief(
        "Long stocks with rising {revision_column} over {window} days,"
        " industry-neutral by {industry_column}.",
        level="concrete",
    )
    assert briefs.problems(b) == []


def test_unknown_slot_is_a_problem():
    assert "unknown slot signal" in briefs.problems(_brief("Buy {signal}."))


def test_a_raw_column_name_is_a_problem():
    b = _brief("Sort on book_to_price.", mechanism="value")
    assert "names column book_to_price" in briefs.problems(b)


def test_a_literal_window_is_a_problem():
    b = _brief("Revisions over the last 20-day stretch drift.")
    assert "literal window" in briefs.problems(b)


def test_vague_takes_no_slot():
    b = _brief("News drifts in {revision_column}.", level="vague")
    assert "vague with a slot" in briefs.problems(b)


@pytest.mark.parametrize(
    "text",
    [
        "Rank {revision_column} over {window}.",
        "Use the z-score of {value_column}.",
        "Take {value_column} / {size_column}.",
    ],
)
def test_middle_must_not_give_away_a_method(text):
    assert "gives away" in briefs.problems(_brief(text))


def test_middle_may_name_evidence_without_a_method():
    b = _brief(
        "Upward {revision_column} tends to keep paying, mostly where"
        " {attention_column} is thin."
    )
    assert briefs.problems(b) == []


def test_concrete_needs_a_column():
    b = _brief("Buy the news.", level="concrete")
    assert "concrete without a slot" in briefs.problems(b)


def test_value_takes_no_condition():
    b = _brief("Cheap wins.", mechanism="value", condition="crowded")
    assert "condition not allowed" in briefs.problems(b)


def test_near_duplicates_keep_the_first():
    texts = [
        "Analysts revise and prices follow slowly for weeks.",
        "Analysts revise and prices follow slowly for months.",
        "Cheap stocks beat expensive ones.",
    ]
    assert briefs.near_duplicates(texts) == {1}


def test_split_is_stable_when_texts_are_added():
    first = [_brief(f"Text number {i} about drift.", split="") for i in range(40)]
    more = [_brief(f"Another text {i} about drift.", split="") for i in range(40)]
    before = {b.id: b.split for b in briefs.assign_split(first)}
    after = {b.id: b.split for b in briefs.assign_split(first + more)}
    assert all(after[i] == s for i, s in before.items())
    assert {"train", "eval"} <= set(before.values())
