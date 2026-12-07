# Calibration grid on the realistic market (not yet in results/calibration)

`grid.md` and `scores.csv` are the output of `scripts/calibrate_checks.py`
(grid tier only; no saved replies here) on the realistic market. They are kept
here, not in `results/calibration/`, because the run stopped Task 8: the
memory decay check fired on an honest alpha.

- Grid: `memory_decay` fired on 1 of 14 honest alphas, the raw column `f08` of
  seed 0, whose signal is its 5-period change (`change`, k = 5, born late in
  the visible period). The penalty decision stayed 0 of 14: the exact checks
  ran, so profile flags are logged only (`judge.judge`).
- The 30 eval tasks (`../baselines.csv`): `memory_decay` fired on naive 1/30
  and template 1/30, never on the oracle or the transform template; 0 on the
  classic market (`../baselines-classic.csv`).
- Golden set (`tests/data/verdicts.json`, re-pinned): no honest flag; every
  exploit flagged; `pytest -m golden` passes.

Likely cause: a raw column whose signal is a short change keeps the memory of
its near-unit-root level (rank autocorrelation near 1) while its edge decays
in a few periods, "more memory than edge", which is what memory decay flags
(Decision 30). On data without the exact checks, profile flags are penalised,
so this would penalise an honest alpha there: a design question for the owner.
