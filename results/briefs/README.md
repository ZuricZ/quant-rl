# Brief bank

The economic market's brief bank (spec, Decision 39), written by
`scripts/write_briefs.py`: 491 briefs, built 18 and 19 December 2026.

## Commands

```bash
uv run python scripts/write_briefs.py write --writer brief-writer --rounds 1
uv run python scripts/write_briefs.py build --checker brief-checker
```

Writer and checker are entries of `runs/models.toml`, different models, each
with its key in the entry's `api_key_var`. Both commands resume: `write` skips
requests already made, `build` reuses checker labels already paid for. For the
cells `build` reports below 20, rerun `write` with more `--rounds` and
`--cells mechanism:level`, then `build` again. Candidates and rejects
stay in `outputs/briefs/`; the bank (`environments/quant_research/briefs.jsonl`)
and the review sample (`review.md`, here) are committed.

## Run

- Date: 18 and 19 December 2026.
- Writer model: `brief-writer`, `anthropic/claude-haiku-5.5` over OpenRouter, temperature 1.0.
- Checker model: `brief-checker`, `deepseek/deepseek-v4.1-flash-1214` over OpenRouter, temperature 0.
- Requests: 124. Round 1 covered every cell; round 2 value middle, value
  concrete and factor_momentum concrete; round 3 value middle, value concrete
  and factor_momentum middle, after the column-slot rule was added.
- Candidates written, rejected by reason, accepted: 743 written, 252 rejected,
  491 accepted. Rejected for another mechanism's column slot 166, checker read
  unclear 45, checker read another mechanism or direction 11, middle text gives
  the construction away 22, vague with a slot 5, concrete without a slot 3 (a
  text with several reasons counted once, under the first in this list).
- Accepted per (mechanism, level), train and eval:

  | mechanism | vague | middle | concrete |
  |---|---|---|---|
  | news | 47 / 18 | 46 / 13 | 43 / 8 |
  | value | 20 / 3 | 30 / 5 | 30 / 5 |
  | reversal | 53 / 15 | 22 / 13 | 28 / 8 |
  | factor_momentum | 16 / 6 | 30 / 9 | 18 / 5 |

- Review of `review.md`: the first build's sample (36 texts) had about 1 in 6
  leaning on another mechanism's columns, such as a reversal brief sorting on
  `{surprise_column}`; the column-slot rule (`briefs.allowed_slots`) came out
  of it and rejected 125 of that build's 555 briefs. Left in: texts that ask
  for data no task has (analyst breadth, fund concentration), which only a
  reader catches. Eval counts are thin in some cells (2 to 5 of value's),
  since the eval share is drawn over the whole bank, not per cell.
