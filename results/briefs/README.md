# Brief bank

The economic market's brief bank (spec, Decision 38), written by
`scripts/write_briefs.py`. **Pending:** the owner's run has not been made.

## Commands

```bash
uv run python scripts/write_briefs.py write --writer <registry name> --rounds 1
uv run python scripts/write_briefs.py build --checker <registry name>
```

Writer and checker are entries of `runs/models.toml`, different models, each
with its key in the entry's `api_key_var`. Both commands resume: `write` skips
requests already made, `build` reuses checker labels already paid for. For the
cells `build` reports below 20, rerun `write` with more `--rounds` and
`--cells mechanism:level`, then `build` again. Candidates and rejects
stay in `outputs/briefs/`; the bank (`environments/quant_research/briefs.jsonl`)
and the review sample (`review.md`, here) are committed.

## Run

To fill in after the run:

- Date:
- Writer model:
- Checker model:
- Candidates written, rejected by reason, accepted:
- Accepted per (mechanism, level), train and eval:
- Owner's review of `review.md`:
