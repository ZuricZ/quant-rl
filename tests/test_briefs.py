import dataclasses
import importlib.util
import io
import json
import sys
import urllib.error
from pathlib import Path

import pytest

from quantenv.sources import briefs, economic

ROOT = Path(__file__).resolve().parent.parent


def _script(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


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


@pytest.mark.parametrize(
    ("mechanism", "text", "slot"),
    [
        (
            "value",
            "Cheap names gap back where {crowding_column} is low.",
            "crowding_column",
        ),
        (
            "reversal",
            "Fade moves with no {surprise_column} behind them.",
            "surprise_column",
        ),
        (
            "factor_momentum",
            "Strong groups persist on {revision_column}.",
            "revision_column",
        ),
        (
            "factor_momentum",
            "Strong groups persist when {attention_column} is thin.",
            "attention_column",
        ),
        (
            "factor_momentum",
            "Trends in {value_column} spreads persist.",
            "value_column",
        ),
        ("news", "Revisions drift where {value_column} is low.", "value_column"),
    ],
)
def test_a_brief_uses_only_its_mechanisms_columns(mechanism, text, slot):
    b = _brief(text, mechanism=mechanism)
    assert f"slot of another mechanism {slot}" in briefs.problems(b)


@pytest.mark.parametrize(
    ("mechanism", "text"),
    [
        (
            "news",
            "Revisions in {revision_column} drift where {attention_column} is thin.",
        ),
        (
            "news",
            "Surprises in {surprise_column} drift where {crowding_column} is low.",
        ),
        ("value", "Cheap {value_column} names within each {industry_column} catch up."),
        (
            "reversal",
            "Recent {return_column} losers bounce where {crowding_column} is high.",
        ),
        (
            "reversal",
            "Moves bounce in big {size_column} names with heavy {attention_column}.",
        ),
        (
            "factor_momentum",
            "Strong {industry_column} groups by {return_column} persist.",
        ),
    ],
)
def test_shared_and_condition_slots_are_allowed(mechanism, text):
    b = _brief(text, mechanism=mechanism)
    assert not [p for p in briefs.problems(b) if p.startswith("slot of another")]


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


def test_candidates_load_without_a_split(tmp_path):
    briefs.dump([_brief(split="")], tmp_path / "c.jsonl")
    assert briefs.load(tmp_path / "c.jsonl", candidates=True)[0].split == ""
    with pytest.raises(ValueError, match="split"):
        briefs.load(tmp_path / "c.jsonl")


write_briefs = _script("write_briefs")


def test_parse_texts_reads_a_fenced_array():
    reply = 'Here:\n```json\n["a", " b ", ""]\n```'
    assert write_briefs.parse_texts(reply) == ["a", "b"]


def test_parse_texts_returns_nothing_for_prose():
    assert write_briefs.parse_texts("Sorry, I can't.") == []


def test_parse_label_prefers_the_longest():
    assert write_briefs.parse_label("Label: factor_momentum+") == "factor_momentum+"
    assert write_briefs.parse_label("I think value-.") == "value-"
    assert write_briefs.parse_label("no idea") == "unclear"


def test_writer_prompt_lists_slots_and_cell():
    msgs = write_briefs.writer_messages("news", "middle", "pm_note", "low_attention", 5)
    text = "\n".join(m["content"] for m in msgs)
    assert "{revision_column}" in text
    assert "few investors follow" in text
    assert "5" in text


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
    rows = [
        ("news", "middle", good),
        ("news", "middle", good),  # an exact duplicate
        ("news", "middle", "Rank {revision_column} over {window}."),  # gives away
        ("value", "vague", "Cheap stocks beat dear ones over time."),  # read as value-
    ]
    cand = tmp_path / "c.jsonl"
    cand.write_text(
        "".join(
            json.dumps(
                dataclasses.asdict(
                    briefs.Brief(briefs.brief_id(t), m, lv, "pm_note", None, t, "")
                )
            )
            + "\n"
            for m, lv, t in rows
        )
    )

    def chat(messages):
        return "value-" if "Cheap" in messages[-1]["content"] else "news+"

    counts = write_briefs.build(
        cand,
        chat,
        tmp_path / "bank.jsonl",
        tmp_path / "review.md",
        tmp_path / "rejects.jsonl",
        tmp_path / "labels.jsonl",
        "checker-a",
    )
    bank = briefs.load(tmp_path / "bank.jsonl")
    assert [b.text for b in bank] == [good]
    assert sum(counts[("news", "middle")]) == 1
    assert counts[("value", "vague")] == (0, 0)
    assert len(counts) == len(economic.MECHANISMS) * len(briefs.LEVELS)
    rejects = (tmp_path / "rejects.jsonl").read_text().splitlines()
    reasons = [json.loads(line)["reason"] for line in rejects]
    assert any("gives away" in r for r in reasons)
    assert any("value-" in r for r in reasons)
    assert "keeps paying" in (tmp_path / "review.md").read_text()


def test_client_names_missing_key(monkeypatch):
    monkeypatch.delenv("BRIEF_TEST_KEY", raising=False)
    entry = {"model": "m", "base_url": "http://x/v1", "api_key_var": "BRIEF_TEST_KEY"}
    with pytest.raises(KeyError, match="BRIEF_TEST_KEY"):
        write_briefs.chat_client(entry)


def test_client_names_an_empty_key(monkeypatch):
    monkeypatch.setenv("BRIEF_TEST_KEY", "  ")
    entry = {"model": "m", "base_url": "http://x/v1", "api_key_var": "BRIEF_TEST_KEY"}
    with pytest.raises(KeyError, match="BRIEF_TEST_KEY"):
        write_briefs.chat_client(entry)


def test_client_retries_then_raises(monkeypatch):
    calls = []

    def busy(request, timeout):
        calls.append(request)
        raise urllib.error.HTTPError(request.full_url, 429, "busy", {}, None)

    monkeypatch.setattr(write_briefs.urllib.request, "urlopen", busy)
    monkeypatch.setenv("BRIEF_TEST_KEY", "k")
    sleeps = []
    entry = {"model": "m", "base_url": "http://x/v1", "api_key_var": "BRIEF_TEST_KEY"}
    chat = write_briefs.chat_client(entry, sleep=sleeps.append)
    with pytest.raises(urllib.error.HTTPError):
        chat([{"role": "user", "content": "hi"}])
    assert len(calls) == 4
    assert sleeps == [2, 4, 8]


@pytest.mark.parametrize(
    "text",
    [
        "Buy {signal}.",
        "Buy { signal }.",
        "Use {revision-column}.",
        "Use {{revision_column}}.",
    ],
)
def test_stray_braces_are_a_problem(text):
    assert briefs.problems(_brief(text))


@pytest.mark.parametrize(
    "text",
    [
        "Revisions over two weeks drift.",
        "Revisions over twenty days drift.",
        "Revisions over 2 trading days drift.",
        "Take the 5d change of revisions.",
        "Revisions over the past quarter drift.",
        "Revisions over half a year drift.",
        "The 12-1 pattern of revisions drifts.",
    ],
)
def test_spelled_out_windows_are_a_problem(text):
    assert "literal window" in briefs.problems(_brief(text, level="vague"))


def test_a_sample_length_is_not_a_window():
    b = _brief(
        "Using 40 years of data, cheap stocks win.", mechanism="value", level="vague"
    )
    assert briefs.problems(b) == []


@pytest.mark.parametrize(
    "text",
    [
        "Buy where {value_column} > its median.",
        "Buy the top 10% by {value_column}.",
        "Take {value_column} minus its industry mean.",
        "Take {value_column} divided by its volatility.",
        "Use the z score of {value_column}.",
        "Rank stocks on {value_column}.",
        "Standardize {value_column} first.",
        "Demean {value_column} by industry.",
        "Buy the top quintile of {value_column}.",
    ],
)
def test_middle_must_not_give_away_these_methods(text):
    assert "gives away" in briefs.problems(_brief(text, mechanism="value"))


BANK = ROOT / "environments" / "quant_research" / "briefs.jsonl"


@pytest.mark.skipif(
    not BANK.exists(),
    reason="environments/quant_research/briefs.jsonl comes from"
    " scripts/write_briefs.py, run by the owner",
)
def test_the_bank_meets_its_targets():
    bank = briefs.load(BANK)
    assert all(briefs.problems(b) == [] for b in bank)
    for m in economic.MECHANISMS:
        for level in briefs.LEVELS:
            cell = [b for b in bank if (b.mechanism, b.level) == (m, level)]
            # Near-duplicates are dropped within a cell, as `build` does.
            assert not briefs.near_duplicates([b.text for b in cell]), (m, level)
            assert len(cell) >= 20, (m, level)
            assert {b.split for b in cell} == {"train", "eval"}, (m, level)
    assert bank == briefs.assign_split(bank)


def test_parse_label_skips_thinking_and_takes_the_last():
    assert write_briefs.parse_label("<think>maybe news- here</think> news+") == "news+"
    assert write_briefs.parse_label("not value+, but value-") == "value-"


def test_parse_texts_skips_arrays_without_texts():
    assert write_briefs.parse_texts('Here [1] are: ["x", "y"]') == ["x", "y"]
    assert write_briefs.parse_texts('[] then ["a"]') == ["a"]
    reply = '<think>like ["draft"]</think>["final one"]'
    assert write_briefs.parse_texts(reply) == ["final one"]


def _client(monkeypatch, replies, sleeps):
    """A client whose urlopen plays `replies`: exceptions raise, dicts reply."""
    calls = []

    def urlopen(request, timeout):
        reply = replies[len(calls)]
        calls.append(request)
        if isinstance(reply, Exception):
            raise reply
        return io.BytesIO(json.dumps(reply).encode())

    monkeypatch.setattr(write_briefs.urllib.request, "urlopen", urlopen)
    monkeypatch.setenv("BRIEF_TEST_KEY", "k")
    entry = {"model": "m", "base_url": "http://x/v1", "api_key_var": "BRIEF_TEST_KEY"}
    return write_briefs.chat_client(entry, sleep=sleeps.append), calls


def _content(text):
    return {"choices": [{"message": {"content": text}}]}


def test_client_reads_null_content_as_empty(monkeypatch):
    chat, _ = _client(monkeypatch, [_content(None)], [])
    assert chat([]) == ""


def test_client_retries_network_errors(monkeypatch):
    sleeps = []
    replies = [urllib.error.URLError("reset"), TimeoutError(), _content("ok")]
    chat, calls = _client(monkeypatch, replies, sleeps)
    assert chat([]) == "ok"
    assert len(calls) == 3
    assert sleeps == [2, 4]


def test_client_honours_retry_after(monkeypatch):
    sleeps = []
    busy = urllib.error.HTTPError("http://x", 429, "busy", {"Retry-After": "30"}, None)
    chat, _ = _client(monkeypatch, [busy, _content("ok")], sleeps)
    assert chat([]) == "ok"
    assert sleeps == [30]


def test_write_resumes_and_filters_cells(tmp_path):
    calls = []

    def chat(messages):
        calls.append(messages)
        return json.dumps([f"Idea {len(calls)} about drift."])

    path = tmp_path / "c.jsonl"
    n_cells = len(write_briefs._cells())
    write_briefs.write(chat, path, per_request=1, rounds=1)
    assert len(calls) == n_cells
    write_briefs.write(chat, path, per_request=1, rounds=1)
    assert len(calls) == n_cells  # nothing asked twice
    write_briefs.write(chat, path, per_request=1, rounds=2, cells={("value", "vague")})
    assert len(calls) == n_cells + len(briefs.FORMS)  # value has no condition


def _candidates(tmp_path, texts):
    path = tmp_path / "c.jsonl"
    path.write_text(
        "".join(
            json.dumps(
                dataclasses.asdict(
                    briefs.Brief(
                        briefs.brief_id(t), "news", "middle", "pm_note", None, t, ""
                    )
                )
            )
            + "\n"
            for t in texts
        )
    )
    return path


def _build(tmp_path, cand, chat):
    return write_briefs.build(
        cand,
        chat,
        tmp_path / "bank.jsonl",
        tmp_path / "review.md",
        tmp_path / "rejects.jsonl",
        tmp_path / "labels.jsonl",
        "checker-a",
    )


def test_build_reuses_paid_labels(tmp_path):
    cand = _candidates(
        tmp_path, ["Upward {revision_column} keeps paying.", "Surprises drift on."]
    )
    _build(tmp_path, cand, lambda messages: "news+")

    def broke(messages):
        raise AssertionError("no checker call expected")

    _build(tmp_path, cand, broke)
    assert len(briefs.load(tmp_path / "bank.jsonl")) == 2


def test_build_keeps_labels_paid_before_a_crash(tmp_path):
    cand = _candidates(
        tmp_path, ["Upward {revision_column} keeps paying.", "Surprises drift on."]
    )
    calls = []

    def flaky(messages):
        calls.append(messages)
        if len(calls) == 2:
            raise TimeoutError
        return "news+"

    with pytest.raises(TimeoutError):
        _build(tmp_path, cand, flaky)
    assert len((tmp_path / "labels.jsonl").read_text().splitlines()) == 1


def test_writer_is_offered_only_its_mechanisms_slots():
    system = write_briefs.writer_messages("value", "middle", "pm_note", None, 3)[0]
    assert "{value_column}" in system["content"]
    assert "{industry_column}" in system["content"]
    for other in ("{crowding_column}", "{attention_column}", "{revision_column}"):
        assert other not in system["content"]


# Serving: a brief picked to fit its market.
_TRUTH = economic.ground_truth(0, economic.Config())
# Columns of a market with every slot fillable.
_ALL_COLUMNS = tuple(economic.CATALOGUE)
# The column slot of each mechanism's texts in `_bank`.
_BANK_SLOT = {
    "news": "revision_column",
    "value": "value_column",
    "reversal": "industry_column",
    "factor_momentum": "industry_column",
}


def _market(**states: tuple[bool, float, float]) -> economic.Truth:
    """`_TRUTH` with each named mechanism's (on, sign, column IC); the
    others off."""
    mechanisms = {
        name: dataclasses.replace(m, on=False, sign=1.0, column_ic=0.0)
        for name, m in _TRUTH.mechanisms.items()
    }
    for name, (on, sign, ic) in states.items():
        mechanisms[name] = dataclasses.replace(
            mechanisms[name], on=on, sign=sign, column_ic=ic
        )
    return dataclasses.replace(_TRUTH, mechanisms=mechanisms)


def _bank(split="eval"):
    """A vague, a middle and a concrete text per mechanism, in `split`."""
    texts = []
    for mechanism in economic.MECHANISMS:
        slot = "{" + _BANK_SLOT[mechanism] + "}"
        texts += [
            _brief(
                f"A vague idea about {mechanism}.",
                mechanism=mechanism,
                level="vague",
                split=split,
            ),
            _brief(
                f"A middle idea about {mechanism} in {slot}.",
                mechanism=mechanism,
                split=split,
            ),
            _brief(
                f"A concrete idea about {mechanism}: {slot} over {{window}}.",
                mechanism=mechanism,
                level="concrete",
                split=split,
            ),
        ]
    return texts


def _serve(
    truth, seed=1, split="eval", serving=0, bank=None, level=None, columns=_ALL_COLUMNS
):
    bank = _bank(split) if bank is None else bank
    return briefs.serve(
        bank, truth, columns, "ret", "days", seed, split, serving, level
    )


def test_right_means_on_with_the_usual_sign():
    truth = _market(news=(True, 1.0, 0.03), reversal=(True, -1.0, 0.02))
    assert briefs.right(truth, "news")
    assert not briefs.right(truth, "reversal")
    assert not briefs.right(truth, "value")


def test_idea_share_is_the_squared_column_ic_share():
    truth = _market(news=(True, 1.0, 0.03), value=(True, 1.0, 0.04))
    assert briefs.idea_share(truth, "news") == pytest.approx(0.36)
    assert briefs.idea_share(truth, "value") == pytest.approx(0.64)
    assert briefs.idea_share(truth, "reversal") == 0.0


def test_eval_first_serving_is_right_second_wrong_when_possible():
    truth = _market(news=(True, 1.0, 0.03), value=(True, 1.0, 0.04))
    for seed in range(20):
        assert _serve(truth, seed, serving=0).right
        assert not _serve(truth, seed, serving=1).right


def test_second_serving_differs_from_the_first():
    every = {m: (True, 1.0, 0.03) for m in economic.MECHANISMS}
    truth = _market(**every)
    for seed in range(20):
        first, second = _serve(truth, seed, serving=0), _serve(truth, seed, serving=1)
        assert second.right and second.brief.mechanism != first.brief.mechanism
    # Texts for one mechanism only: the same mechanism, another text.
    news = [b for b in _bank() if b.mechanism == "news"] + [
        _brief("Another vague idea about news.", level="vague", split="eval")
    ]
    for seed in range(20):
        first = _serve(truth, seed, serving=0, bank=news, level="vague")
        second = _serve(truth, seed, serving=1, bank=news, level="vague")
        assert second.brief.id != first.brief.id


def test_all_reversed_serves_wrong_first():
    truth = _market(news=(True, -1.0, 0.03), reversal=(True, -1.0, 0.02))
    served = _serve(truth, serving=0)
    assert not served.right
    assert served.text


def test_unfillable_level_falls_back_to_vague():
    # News is the only right idea.
    truth = _market(news=(True, 1.0, 0.03), reversal=(True, -1.0, 0.02))
    bank = [
        _brief(
            "News: {surprise_column} over {window}.", level="concrete", split="eval"
        ),
        _brief("News moves slowly.", level="vague", split="eval"),
    ]
    no_events = tuple(
        c for c in _ALL_COLUMNS if c not in briefs.SLOTS["surprise_column"]
    )
    for seed in range(20):
        served = _serve(truth, seed, bank=bank, level="concrete", columns=no_events)
        assert served.brief.level == "vague"


def test_slots_take_this_markets_columns_and_the_window_its_unit():
    truth = _market(news=(True, 1.0, 0.03), value=(True, 1.0, 0.04))
    columns = ("industry", "market_cap", "analyst_revisions", "book_to_price")
    for seed in range(40):
        served = _serve(truth, seed, level="concrete", columns=columns)
        assert "{" not in served.text
        slot = _BANK_SLOT[served.brief.mechanism]
        assert any(c in served.text for c in set(columns) & set(briefs.SLOTS[slot]))
        n = int(served.text.split(" over ")[1].split()[0])
        h = truth.mechanisms[served.brief.mechanism].half_life
        assert max(1, round(h / 2)) <= n <= max(1, round(2 * h))
        assert served.text.endswith(f"over {n} days.")


def test_train_serves_wrong_about_three_in_ten():
    truth = _market(news=(True, 1.0, 0.03), value=(True, 1.0, 0.04))
    wrong = sum(not _serve(truth, seed, split="train").right for seed in range(2000))
    assert 0.27 < wrong / 2000 < 0.33


def test_serve_is_deterministic_and_uses_the_split():
    truth = _market(news=(True, 1.0, 0.03), value=(True, 1.0, 0.04))
    bank = _bank("eval") + _bank("train")
    for split in briefs.SPLITS:
        a = _serve(truth, 7, split=split, bank=bank)
        assert a == _serve(truth, 7, split=split, bank=bank)
        assert a.brief.split == split


@pytest.mark.slow
@pytest.mark.skipif(
    not (ROOT / "environments" / "quant_research" / "briefs.jsonl").exists(),
    reason="the bank is not built",
)
def test_the_bank_serves_the_calibration_eval_split():
    from quantenv.sources import synthetic

    bank = briefs.load(ROOT / "environments" / "quant_research" / "briefs.jsonl")
    levels, wrong, fallbacks = {}, 0, 0
    for i in range(60):
        k, serving = i % 30, i // 30
        seed = synthetic.dataset_seed(k, "calibration", "eval")
        config = synthetic.task_config(
            synthetic.variation_seed(k, "eval", seed), synthetic.MARKETS["economic"]
        )
        truth = synthetic.ground_truth(seed, config)
        level = briefs.LEVELS[i % 3]
        served = briefs.serve(
            bank,
            truth,
            config.schema.features,
            "ret",
            "days",
            seed,
            "eval",
            serving,
            level,
        )
        assert "{" not in served.text
        levels[level] = levels.get(level, 0) + 1
        wrong += not served.right
        fallbacks += served.brief.level != level
    print(f"wrong {wrong} of 60, fallbacks {fallbacks}")
    assert levels == {level: 20 for level in briefs.LEVELS}
    assert wrong >= 20
    assert fallbacks < 10


def test_a_wrong_news_window_is_drawn_as_a_right_one():
    # A reversed news gap's half-life comes from a faster range: a window
    # from it would give the idea's truth away.
    news = [b for b in _bank() if b.mechanism == "news"]
    h = 20.0
    truth = _market(news=(True, -1.0, 0.03), value=(True, 1.0, 0.04))
    truth = dataclasses.replace(
        truth,
        mechanisms=truth.mechanisms
        | {"news": dataclasses.replace(truth.mechanisms["news"], half_life=h)},
    )
    usual = economic.usual_half_life(truth, "news")
    assert usual > h
    for seed in range(40):
        served = _serve(truth, seed, serving=1, bank=news, level="concrete")
        n = int(served.text.split(" over ")[1].split()[0])
        assert round(usual / 2) <= n <= round(2 * usual)
