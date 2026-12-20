# Serve briefs in tasks: the brief fits the market

Item 3 of the economic market design's order of work
(`2026-12-14-economic-market-design.md`, "Briefs" > "Per task"), lean cut,
approach B. Owner's choices, 19 and 20 December 2026: the lean cut, and
"pick the brief to fit the market" over "steer the market to fit the brief".

## Intent

Tasks on the economic market start from a research idea from the desk that
may be right or wrong in this market (design, G1 and G2), so that an eval and,
later, RL measure and train "turn an idea into an alpha, after checking it
against the data", not only "search columns". The owner wants this quickly
and reliably, as the first of: serve briefs, eval with briefs against day 17,
review the flags, RL training.

## Goals

- Every economic-market task of the main taskset carries one brief from the
  bank (`environments/quant_research/briefs.jsonl`, Decision 39), from its
  split's texts, with its slots filled with this market's columns.
- The brief's truth in its market is known exactly and logged.
- The eval split is the 30 markets of today's eval split, each served twice,
  so its results pair with day 17 (no brief) and the economic baselines on
  identical data.
- Metrics say how far a submission followed the idea.

## Non-goals (this round)

- The cross-task gap over sibling markets and code similarity (design,
  Metrics). Both before RL training, not now.
- The no-tools taskset. Unchanged; its prompt carries no brief.
- Markets other than the economic one. Unchanged, bit for bit.
- Any change to the generator, the oracle, the calibration or the baselines.

## Anti-goals

- A brief that leaks its truth: nothing in the prompt may say or hint whether
  this task's idea holds.
- Changing the economic markets: every eval market must be the same draw as
  day 17's and `results/economic/baselines.csv`'s, or the pairing is lost.
- Filtering or redrawing markets at run time (design: "Nothing is filtered at
  run time").

## Constraints

- `quantenv/` stays generic; the brief choice is simulator knowledge and lives
  in `quantenv/sources/` (CLAUDE.md).
- Polars only, Google docstrings, Python 3.12 annotations, no dead code
  (CLAUDE.md).
- The grader runs in the task image, so a grader change bumps it:
  `quant-research:0.1.10`; environment 0.1.22. A spec decision, Decision 40,
  records the departure from the design's per-task flow.
- The choice is deterministic from the task's dataset seed (which comes from
  the secret), so an eval task always gets the same brief and the brief
  cannot be predicted from the task index.

## Approaches

- **A. Steer the market to fit the brief** (the design's per-task flow): draw
  the idea's mechanism and truth first, then make the generator set that
  mechanism dominant, small, off or reversed. Exact truth mix and a strong
  "right"; but every market changes, so the oracle band (G7), the baselines
  and the image all have to be redone, and day 17 no longer pairs. Not
  chosen.
- **B. Pick the brief to fit the market** (chosen): the generator is
  untouched; the market's drawn mechanisms decide which ideas are right
  and which are wrong, and the brief is picked accordingly. Same markets as
  day 17 and the baselines, no recalibration; "right" is weaker (the brief's
  mechanism carries its share of the oracle, roughly 1/n of n active ones),
  and the truth mix is what the markets allow.
- Rejected outright: drawing markets until one fits (run-time filtering, an
  anti-goal of the design).

## The design

### Truth of an idea in a market

For a market's `economic.Truth` and a mechanism m:

- **right**: m is on with its usual sign (`MechanismTruth.on` and sign > 0);
- **wrong**: m is off, or on with the opposite sign (news and reversal only,
  `economic.WRONG_SIGN`).

Logged with it, `idea_share`: m's squared column IC over the sum of the
active mechanisms' squared column ICs (0 when wrong-by-off). It stands in for
the design's "partly right", which approach B cannot force: an analysis can
cut right ideas by share afterwards. Calibration secret: 8 of the 30 eval
markets and 112 of 400 train markets have all four mechanisms on with usual
signs, so no wrong idea exists in them.

### Which brief a task gets

Per task, from its dataset seed, a split ("train" or "eval") and, for eval, a
slot (first or second serving of the market):

1. **Truth.** Eval: the first serving is right; the second is wrong when the
   market has a wrong mechanism, else right with a different mechanism than
   the first. Train: wrong with chance 0.3 when the market has a wrong
   mechanism, else right (my call; the design's 60/20/20 becomes about
   70/30 with partly-right folded into right).
2. **Mechanism:** uniformly among the mechanisms with that truth.
3. **Level:** eval, cycled over the 60 tasks so each level has 20; train,
   uniform.
4. **Text:** uniformly among the split's bank texts for (mechanism, level)
   whose slots this market can fill (below); the form and condition are
   whatever that text has. A condition always holds when its mechanism is on
   (attention and crowding always act on news and reversal), so it needs no
   steering.

If no text of the drawn level is fillable, the brief falls back to the
mechanism's vague texts, which have no slots and so always fill; the
fallback is counted in a test over the calibration secret's eval and first
400 train tasks. Edge cases (my calls): a market always has at least two
mechanisms on (`Config.active` is 2 to 4), but if every active one is
reversed there is no right idea, and the first serving is wrong instead; an
eval market with no second mechanism of the needed truth serves the first
mechanism again with another text.

### Filling slots

- A column slot takes one of this market's columns among the slot's
  candidates (`briefs.SLOTS`), drawn from the seed; `return_column` takes the
  schema's return column; `industry_column` and `size_column` their fixed
  columns.
- `{window}` takes a lookback within a factor of two of the mechanism's
  half-life as drawn with its usual sign (`economic.usual_half_life`: a
  reversed news gap draws from a faster range, which would leak the truth;
  final review, 20 December 2026) (Decision 39; the generator's half-lives are in periods),
  rounded to a whole number, written with its unit: "N days" when the
  timestamp column is a Date (daily bars), "N periods" when it is a
  Datetime (no hardcoded date
  column or bar, CLAUDE.md). Bank texts use `{window}` as a noun ("returns
  over {window}"), so a bare number would not read.

### The prompt

On the economic market the prompt's Request section (empty there, since the
style is "any") becomes:

```
## Brief

An idea from the desk for this market:

> <filled text>
```

Nothing else changes in the prompt. The lead-in neither promises nor doubts
the idea (my call, to check): the agent learns that ideas can fail from the
tasks, not from the prompt.

### Metrics

Logged per episode, never in the reward, beside today's:

- `idea_right` (1 or 0), `idea_share`, the brief's level, form and mechanism
  as indicator metrics (Hosted Training drops strings, so one 0/1 metric per
  value), and the brief's id in the trace's info;
- `idea_ic`: rank IC, on the hidden periods, of the submission's predictions
  against the idea's reference signal, computed in the grader the way
  `style_ics` is today. The reference is the brief's mechanism's ranked
  proxy, built with the oracle's proxy steps, in the brief's stated
  (usual) direction, not the market's: it measures how far the agent
  followed the idea, right or wrong. It exists for an off mechanism too,
  since its columns still observe its driver. 0 for invalid or flagged
  submissions and when the reference is constant, never NaN (Hosted
  Training drops NaN metrics), like `honest_style_ic`.
- Where they are computed: `idea_right`, `idea_share` and the indicators on
  the host from `economic.ground_truth` (the host already rebuilds the truth
  in `validate`; nothing reaches the agent); only `idea_ic` needs the hidden
  data, so only it goes through the grader, which receives the mechanism's
  name in its request.

### Eval split

`EVAL_TASKS` becomes 60 on the economic market: task i serves market
i mod 30 (the dataset seed and variation of today's eval task i mod 30) as
serving i div 30. The mapping lives in the taskset (`QuantResearchTask`'s
seed and variation properties); `quantenv/sources/briefs.py` receives the
dataset seed, the split and the serving as plain arguments. Scripts that
count eval tasks (`run_models.py`, `results.py`, the e2e test) follow
`EVAL_TASKS` per market. Other markets keep 30. Train tasks keep their
seeds; the brief comes from the train texts. The economic market's style is
always "any", so its Request section is always empty and the Brief section
takes its place.

### Release

Image `quant-research:0.1.10` (the grader computes `idea_ic`), environment
0.1.22, Decision 40 in the build spec, `docs/Publishing.md` unchanged.

## Left to the builder

- Where `idea_ic`'s reference signal is built (it must reuse the oracle's
  proxy steps, not a second implementation).
- The exact hash streams for the draws, as long as they derive from the
  dataset seed and are independent of the market's own draws.
- Names of the new functions and metrics beyond those above.

## Calls to check (mine, not the owner's)

- Train truth mix 70/30 where a wrong idea exists.
- The brief's lead-in, neutral on whether the idea holds.
- `idea_share` instead of a "partly right" label.
- Eval levels cycled, 20 per level; truth cells uneven (about 37 right,
  23 wrong at the calibration secret).
