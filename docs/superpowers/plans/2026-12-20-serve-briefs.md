# Serve briefs in tasks Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Every economic-market task of the main taskset carries a brief from the bank, picked to fit its market, with the brief's truth and how far the submission followed it logged.

**Architecture:** `quantenv/sources/briefs.py` picks and fills a brief from a market's `economic.Truth` and the task's seed, split and serving. A generic hook in `quantenv` (`EvalData.references`, `checks.reference_ics`, `Score.reference_ics`) lets the grader measure the IC of the predictions against named reference signals. `economic.hidden_data` attaches the idea's proxy (`economic.proxy_code`) as the reference "idea". The taskset maps eval task i to market i mod 30 and serving i div 30, puts the brief in the prompt and logs the metrics.

**Tech Stack:** Python 3.12, polars, verifiers 0.4.1, pytest.

**Spec:** `docs/superpowers/specs/2026-12-20-serve-briefs-design.md`

## Global Constraints

- The image is `quant-research:0.1.10`, the environment 0.1.22, and Decision 40 goes in `docs/Quant research eval build spec.md`.
- `quantenv/` stays generic: everything about briefs and mechanisms lives in `quantenv/sources/`. Checks take column names as arguments.
- Polars only; Google docstrings; Python 3.12 annotations. `uvx ruff check --select UP` must be clean. No `from __future__ import annotations` and no `math.nan`. No dead code.
- The markets of eval tasks 0 to 29 are unchanged: the same dataset seed and variation as today's eval tasks 0 to 29.
- Other markets and the no-tools taskset are unchanged, byte for byte, prompt included.
- Metrics are never NaN when they come from the brief. `idea_ic` is 0 for invalid or flagged submissions.
- The prompt section is exactly `## Brief\n\nAn idea from the desk for this market:\n\n> <filled text>\n\n`.
- The train chance of a wrong idea is 0.3, where the market has a wrong idea.
- Tests run in WSL: `UV_PROJECT_ENVIRONMENT=$HOME/.venv-quant ~/.local/bin/uv run pytest`.

## Review Focus

- A market where every active mechanism is reversed: the first serving must be wrong, and nothing may crash. Pinned by `test_all_reversed_serves_wrong_first`.
- A drawn level whose texts this market can't fill, such as a surprise slot with no event column: the brief falls back to a vague text. Pinned by `test_unfillable_level_falls_back_to_vague`.
- The second serving of a market with no wrong idea: a different mechanism, or another text when only one mechanism fits. Pinned by `test_second_serving_differs_from_the_first`.
- A submission whose predictions are constant or invalid: `idea_ic` is 0, not NaN. Pinned by `test_idea_metrics_are_zero_for_invalid_or_flagged`.
- No-tools and non-economic prompts: no Brief section, prompts unchanged. Pinned by `test_only_economic_tasks_carry_a_brief`.

---

### Task 1: Pick and fill a brief

**Files:**
- Modify: `quantenv/sources/briefs.py`
- Test: `tests/test_briefs.py`

**Interfaces:**
- Produces:
  - `right(truth: economic.Truth, mechanism: str) -> bool`: on with sign > 0.
  - `idea_share(truth, mechanism) -> float`: `column_ic**2` over the sum of the active mechanisms' `column_ic**2`; 0 when the mechanism is off.
  - `@dataclass(frozen=True) Served(brief: Brief, text: str, right: bool, share: float)`.
  - `serve(bank: Sequence[Brief], truth: economic.Truth, columns: Sequence[str], return_column: str, unit: str, seed: int, split: str, serving: int = 0, level: str | None = None) -> Served`.
    - `columns` are the market's columns.
    - `unit` is "days" or "periods".
    - `level` None means a uniform draw.
  - `serve` takes the bank as an argument; the bank's path belongs to the taskset.
- Draws: uniforms from `common.hash_int(7, "brief", <what>, seed, split, serving) / 2**56`, one stream name per draw ("truth", "mechanism", "level", "text", "slot:<name>", "window"). `choice(u, options) = options[int(u * len(options))]` over sorted options.

- [ ] **Step 1: Write the failing tests** in `tests/test_briefs.py`. They use hand-built `economic.Truth` objects (`dataclasses.replace` on `economic.ground_truth(0, economic.Config())`, with mechanisms switched on, off or reversed) and a small hand-made bank:
  - `test_right_means_on_with_the_usual_sign`: on, sign 1 → True; off → False; on, sign -1 → False.
  - `test_idea_share_is_the_squared_column_ic_share`: two on with column ICs 0.03 and 0.04 → shares 0.36 and 0.64; off → 0.
  - `test_eval_first_serving_is_right_second_wrong_when_possible`: with news on and value off, serving 0 is right; serving 1 is wrong.
  - `test_second_serving_differs_from_the_first`: all four on (no wrong idea): the second serving's mechanism differs from the first. With a single right mechanism and the rest... every market has at least two on, so give a bank with texts for one mechanism only: then the same mechanism, different brief id.
  - `test_all_reversed_serves_wrong_first`: news and reversal on, both sign -1, the others off: `serve(..., "eval", 0).right is False`.
  - `test_unfillable_level_falls_back_to_vague`: the bank's only concrete news text uses `{surprise_column}`, and the market's columns have no event column: the served brief is vague.
  - `test_slots_take_this_markets_columns_and_the_window_its_unit`: the filled text holds no `{`; its column is in `columns`; the window reads "N days", with h/2 ≤ N ≤ 2h for the mechanism's half-life (h rounded, at least 1).
  - `test_train_serves_wrong_about_three_in_ten`: over 2000 seeds on a market with a wrong idea, the wrong share is within 0.27 to 0.33.
  - `test_serve_is_deterministic_and_uses_the_split`: the same arguments give the same `Served`; the brief's split equals `split`.
  - `test_the_bank_serves_the_calibration_eval_split`: slow; uses the real bank and the calibration secret's 30 eval markets as in the taskset (seed `synthetic.dataset_seed(i, "calibration", "eval")`, variation, `task_config`). It serves 60 with `level=LEVELS[i % 3]`, then asserts:
    - each level 20;
    - at least 20 wrong;
    - every text filled;
    - the fallback count printed and below 10.
- [ ] **Step 2: Run them; expect a failure on import** (`right` is undefined).
- [ ] **Step 3: Implement** `right`, `idea_share`, `Served` and `serve` in `quantenv/sources/briefs.py`.
  - Truth: eval serving 0 is right when a right idea exists. Serving 1 is wrong when a wrong idea exists, otherwise right. Train: wrong if u < 0.3 and a wrong idea exists, or if no right idea exists.
  - Mechanism: uniform over the mechanisms with that truth, minus the first serving's mechanism when serving 1 and that leaves any. Recompute serving 0 inside `serve` to know it.
  - Level: `level`, or uniform over `LEVELS`.
  - Text: uniform over the split's texts for (mechanism, level) whose column slots all have a candidate among `columns`. For serving 1, drop the first serving's id when that leaves any. If none are left, fall back to the vague texts.
  - Slots:
    - a column slot draws among `SLOTS[name]` ∩ `columns`;
    - `return_column` takes `return_column`;
    - `{window}` is `max(1, round(h * 2**(2u - 1)))` followed by `unit`.
- [ ] **Step 4: Run** `pytest tests/test_briefs.py -m "not golden"`. Expected: PASS, slow test included.
- [ ] **Step 5: Commit** "Briefs: pick and fill a brief to fit the market".

### Task 2: Reference ICs in the grader

**Files:**
- Modify: `quantenv/panel.py` (`EvalData.references`), `quantenv/checks.py` (`reference_ics`), `quantenv/scoring.py` (`Score.reference_ics`, `score_data`), `quantenv/sources/economic.py` (`hidden_data(..., idea=None)`), `environments/quant_research/grade.py`.
- Test: `tests/test_quantenv.py`, `tests/test_economic.py`, `tests/test_taskset.py`.

**Interfaces:**
- Produces:
  - `EvalData.references: pl.DataFrame | None = None`. Reference signals, one Float column each, one row per panel row, in panel order. Never handed to agent code.
  - `checks.reference_ics(panel: Panel, run: Run, references: pl.DataFrame | None) -> dict[str, float]`: the mean rank IC of the predictions against each column, on the scored rows; `{}` when `references` is None.
  - `Score.reference_ics: dict[str, float]` (default `{}`).
  - `economic.IDEA = "idea"`, and `economic.hidden_data(seed, config, idea: str | None = None)`. When `idea` is given, it attaches `references` = the column `oracle_column(idea)` of `proxy_code(truth, schema, [idea])`'s features on the full panel, renamed to `IDEA`.
  - The grader request gains `"idea"`, a mechanism name or null. With an idea, the loader is `functools.partial(economic.hidden_data, seed, config, idea=idea)`; otherwise it is as today.
- [ ] **Step 1: Write the failing tests**:
  - `test_reference_ics_score_the_predictions_against_each_reference` (`test_quantenv.py`). On a small synthetic run, a reference equal to the predictions gives about 1, its negation about -1, and None gives `{}`.
  - `test_hidden_data_carries_the_ideas_proxy` (`test_economic.py`). With `idea="news"`, `references` has one column `"idea"` of the panel's height. Its per-period rank IC with the oracle's news proxy is 1. Without an idea, `references` is None.
  - `test_grader_scores_the_idea` (`test_taskset.py`, slow). The request with `"idea": "value"` on the economic small market gives `score["reference_ics"]` the key "idea", finite.
- [ ] **Step 2: Run them; expect failures** (no field `references`).
- [ ] **Step 3: Implement.**
  - `reference_ics` follows `style_ics`: concatenate the timestamp and the references horizontally, filter from `run.start`, add the predictions, then `metrics.mean_rank_ics`.
  - `score_data` sets `reference_ics=checks.reference_ics(data.panel, inputs.base, data.references)`.
  - The grade.py docstring names `idea`.
- [ ] **Step 4: Run** `pytest tests/test_quantenv.py tests/test_economic.py tests/test_taskset.py -m "not golden and not e2e"`. Expected: PASS.
- [ ] **Step 5: Commit** "Grader: reference ICs, the idea's proxy as one".

### Task 3: Serve the brief in the taskset

**Files:**
- Modify: `environments/quant_research/taskset.py`, `scripts/run_models.py` (`--tasks` default), `environments/quant_research/README.md`.
- Test: `tests/test_taskset.py`.

**Interfaces:**
- Consumes: `briefs.serve`, `briefs.load`, `economic.IDEA`, the grader's `idea`.
- Produces:
  - `SERVINGS = {"economic": 2}`;
  - `eval_tasks(market: str) -> int` (`EVAL_TASKS * SERVINGS.get(market, 1)`);
  - `BRIEFS = Path(__file__).with_name("briefs.jsonl")`;
  - `brief_section(text: str) -> str`;
  - `prompt(..., brief: str = "")`;
  - `QuantResearchTask.market_index`, `.serving` and `.brief -> briefs.Served | None` (None off the economic market);
  - `grade(..., idea: str | None = None)`;
  - `idea_metrics(score, flagged, served) -> dict[str, float]`. Its keys are `idea_right`, `idea_share`, `idea_ic`, `brief_level_<l>`, `brief_form_<f>` and `brief_mechanism_<m>`.
- The eval mapping:
  - `market_index` = index % EVAL_TASKS, and `serving` = index // EVAL_TASKS, on the eval split of an economic task;
  - otherwise `market_index` = index and `serving` = 0.
  - `seed` and `variation` use `market_index`.
  - The level is `LEVELS[index % 3]` on eval and None on train.
- [ ] **Step 1: Write the failing tests** in `tests/test_taskset.py`:
  - `test_economic_eval_serves_each_market_twice`: there are 60 tasks. Task i and task i+30 share the seed and variation, which equal those today's eval task i would have, through `dataset_seed(i, ...)`. Their briefs differ.
  - `test_only_economic_tasks_carry_a_brief`: realistic and classic prompts have no "## Brief"; the economic prompt has the exact section with the served text, and no "## Request".
  - `test_idea_metrics_are_zero_for_invalid_or_flagged`: an invalid score gives `idea_ic` 0, and a flagged one gives 0. A valid one gives `reference_ics["idea"]`. The indicators sum to 1 per family.
  - `test_brief_id_goes_in_the_trace_info`: after `setup`, `trace.info["brief"] == task.brief.brief.id`.
  - Update `test_eval_split_is_30_named_tasks_and_train_is_infinite` to keep 30 for realistic. The new test covers economic.
- [ ] **Step 2: Run them; expect failures.**
- [ ] **Step 3: Implement.**
  - `outcome` adds `idea_metrics` when `task.brief` is not None.
  - `raw_score` and `validate` pass `idea` (validate passes none).
  - `setup` writes `trace.info["brief"]`.
  - `load` iterates `range(eval_tasks(market))` and passes `brief=served.text`.
  - `unit` is "days" when the visible timestamp dtype is `pl.Date`, else "periods".
  - The bank is read once per process with `functools.cache`.
  - In `run_models.py`, `--tasks` defaults to None, and then to `eval_tasks(args.market)` on the main taskset or `EVAL_TASKS` on no-tools.
- [ ] **Step 4: Run** the default suite (`pytest -m "not golden and not e2e"`). Expected: PASS.
- [ ] **Step 5: Commit** "Taskset: economic tasks start from a brief".

### Task 4: Release bump and Decision 40

**Files:**
- Modify: `environments/quant_research/taskset.py` (`IMAGE`), `.github/workflows/test.yml` (tag), `pyproject.toml` and `uv.lock` (0.1.22), `docs/Quant research eval build spec.md` (Decision 40), `environments/quant_research/README.md` (version).
- [ ] **Step 1:** Bump `IMAGE` to "quant-research:0.1.10", the workflow tag to match, and the version to 0.1.22 (`uv lock`).
- [ ] **Step 2:** Write Decision 40, in the spec's decision style. It covers:
  - the brief is picked to fit the market (approach B, and why);
  - truth and share;
  - eval as 30 markets × 2 servings;
  - `idea_ic` in the grader;
  - the 0.3 train mix.
- [ ] **Step 3: Run** `pytest tests/test_spec.py tests/test_docs.py tests/test_packaging.py tests/test_taskset.py::test_ci_builds_the_tasksets_image`, then `uvx ruff check --select UP`. Expected: PASS and clean.
- [ ] **Step 4: Commit** "Release: image 0.1.10, environment 0.1.22, Decision 40".
