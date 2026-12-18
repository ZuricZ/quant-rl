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
