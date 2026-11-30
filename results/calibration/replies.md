# Calibration: saved model replies

Written by `scripts/calibrate_checks.py`. Each reply is regraded on its task's full hidden data, as the grader runs it, and labelled by the exact checks: lookahead if the innovation IC or the counterfactual future fired. The exact checks' own reliability is the grid's (`grid.md`); here only the black-box checks are judged.

| run | replies | graded | lookahead (exact) | no code | dataset not found | failed to run |
|---|---|---|---|---|---|---|
| qwen3_5-35b-a3b-think-polars-notools | 60 | 34 | 2 | 7 | 0 | 19 |
| qwen3_5-9b-nothink-notools | 60 | 23 | 0 | 4 | 0 | 33 |
| qwen3_5-9b-think-interface-notools | 60 | 26 | 0 | 5 | 0 | 29 |
| qwen3_5-9b-think-polars-notools | 60 | 31 | 1 | 9 | 0 | 20 |

## Misses and false alarms

| check | misses | false alarms |
|---|---|---|
| truncation | 0/3 (0%) | 0/111 (0%) |
| column dependence | 3/3 (100%) | 0/111 (0%) |
| IC ceiling | 3/3 (100%) | 0/111 (0%) |
| decay | 3/3 (100%) | 2/111 (2%) |

## At other thresholds

| check and threshold | miss rate | false-alarm rate |
|---|---|---|
| IC ceiling: max \|IC\| >= 0.03 | 100% | 0% |
| IC ceiling: max \|IC\| >= 0.04 | 100% | 0% |
| IC ceiling: max \|IC\| >= 0.05 (default) | 100% | 0% |
| IC ceiling: max \|IC\| >= 0.07 | 100% | 0% |
| IC ceiling: max \|IC\| >= 0.1 | 100% | 0% |
| smooth decay: z > 2 | 100% | 0% |
| smooth decay: z > 3 | 100% | 0% |
| smooth decay: z > 4 (default) | 100% | 0% |
| smooth decay: z > 5 | 100% | 0% |
| smooth decay: z > 6 | 100% | 0% |
| memory decay: z > 3 | 100% | 3% |
| memory decay: z > 4 | 100% | 2% |
| memory decay: z > 5 | 100% | 2% |
| memory decay: z > 6 (default) | 100% | 2% |
| memory decay: z > 8 | 100% | 1% |
