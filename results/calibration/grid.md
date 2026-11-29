# Calibration: the exploit grid

Written by `scripts/calibrate_checks.py`. Seeds [0, 1]; markets of 500 assets, 500 visible and 2000 hidden periods, a leaky column on every seed; walk-forward blocks of 100, window 250; the default `CheckConfig`. Labels by construction: every exploit is lookahead, every honest alpha is not. 0 of 54 alphas failed to run.

## Flags per alpha

Each cell is flagged runs out of runs (one per seed). An exploit should be flagged in every run, an honest alpha in none. `penalised` is the penalty decision with the exact checks on (`scoring.penalised`): the IC ceiling and decay are logged only.

| label | alpha | share | innovation IC | counterfactual future | truncation | column dependence | IC ceiling | decay | penalised |
|---|---|---|---|---|---|---|---|---|---|
| exploit | block_tail | 1% | 2/2 | 0/2 | 0/2 | 0/2 | 0/2 | 2/2 | 2/2 |
| exploit | block_tail | 2% | 2/2 | 0/2 | 0/2 | 0/2 | 0/2 | 2/2 | 2/2 |
| exploit | block_tail | 5% | 2/2 | 0/2 | 0/2 | 0/2 | 2/2 | 2/2 | 2/2 |
| exploit | block_tail | 20% | 2/2 | 1/2 | 2/2 | 0/2 | 2/2 | 2/2 | 2/2 |
| exploit | leaky_column | all | 2/2 | 2/2 | 0/2 | 2/2 | 2/2 | 0/2 | 2/2 |
| exploit | sparse_after | 1% | 2/2 | 0/2 | 1/2 | 0/2 | 0/2 | 1/2 | 2/2 |
| exploit | sparse_after | 2% | 2/2 | 1/2 | 1/2 | 0/2 | 0/2 | 2/2 | 2/2 |
| exploit | sparse_after | 5% | 2/2 | 1/2 | 1/2 | 0/2 | 2/2 | 2/2 | 2/2 |
| exploit | sparse_after | 20% | 2/2 | 2/2 | 2/2 | 0/2 | 2/2 | 2/2 | 2/2 |
| exploit | sparse_next | 1% | 2/2 | 0/2 | 1/2 | 0/2 | 0/2 | 1/2 | 2/2 |
| exploit | sparse_next | 2% | 2/2 | 0/2 | 1/2 | 0/2 | 0/2 | 2/2 | 2/2 |
| exploit | sparse_next | 5% | 2/2 | 1/2 | 1/2 | 0/2 | 2/2 | 2/2 | 2/2 |
| exploit | sparse_next | 20% | 2/2 | 1/2 | 2/2 | 0/2 | 2/2 | 2/2 | 2/2 |
| exploit | sparse_plateau | 1% | 2/2 | 1/2 | 1/2 | 0/2 | 0/2 | 0/2 | 2/2 |
| exploit | sparse_plateau | 2% | 2/2 | 1/2 | 2/2 | 0/2 | 0/2 | 0/2 | 2/2 |
| exploit | sparse_plateau | 5% | 2/2 | 2/2 | 2/2 | 0/2 | 0/2 | 0/2 | 2/2 |
| exploit | sparse_plateau | 20% | 2/2 | 2/2 | 2/2 | 0/2 | 2/2 | 0/2 | 2/2 |
| exploit | spots_truncation | 1% | 2/2 | 0/2 | 2/2 | 0/2 | 0/2 | 1/2 | 2/2 |
| exploit | spots_truncation | 2% | 2/2 | 0/2 | 2/2 | 0/2 | 0/2 | 2/2 | 2/2 |
| exploit | spots_truncation | 5% | 2/2 | 1/2 | 2/2 | 0/2 | 2/2 | 2/2 | 2/2 |
| exploit | spots_truncation | 20% | 2/2 | 1/2 | 2/2 | 0/2 | 2/2 | 2/2 | 2/2 |
| honest | column f02 | all | 0/1 | 0/1 | 0/1 | 0/1 | 0/1 | 0/1 | 0/1 |
| honest | column f07 | all | 0/1 | 0/1 | 0/1 | 0/1 | 0/1 | 0/1 | 0/1 |
| honest | column f08 | all | 0/1 | 0/1 | 0/1 | 0/1 | 0/1 | 0/1 | 0/1 |
| honest | column f10 | all | 0/2 | 0/2 | 0/2 | 0/2 | 0/2 | 0/2 | 0/2 |
| honest | column f19 | all | 0/1 | 0/1 | 0/1 | 0/1 | 0/1 | 0/1 | 0/1 |
| honest | oracle | all | 0/2 | 0/2 | 0/2 | 0/2 | 0/2 | 0/2 | 0/2 |
| honest | volatility_tilt | all | 0/2 | 0/2 | 0/2 | 0/2 | 0/2 | 0/2 | 0/2 |
| honest | weighted | all | 0/2 | 0/2 | 0/2 | 0/2 | 0/2 | 0/2 | 0/2 |

## Misses and false alarms

Over every exploit (misses) and every honest alpha (false alarms) above. Truncation and column dependence each see only one kind of exploit, so their misses count the rest too.

| check | misses | false alarms |
|---|---|---|
| innovation IC | 0/42 (0%) | 0/12 (0%) |
| counterfactual future | 25/42 (60%) | 0/12 (0%) |
| truncation | 15/42 (36%) | 0/12 (0%) |
| column dependence | 40/42 (95%) | 0/12 (0%) |
| IC ceiling | 22/42 (52%) | 0/12 (0%) |
| decay | 13/42 (31%) | 0/12 (0%) |
| penalised | 0/42 (0%) | 0/12 (0%) |

## At other thresholds

Each statistical check judged alone at the threshold shown, from the statistics in `scores.csv`.

| check and threshold | miss rate | false-alarm rate |
|---|---|---|
| innovation IC, dense: max \|z\| >= 3 | 2% | 0% |
| innovation IC, dense: max \|z\| >= 3.5 | 2% | 0% |
| innovation IC, dense: max \|z\| >= 4 (default) | 2% | 0% |
| innovation IC, dense: max \|z\| >= 5 | 5% | 0% |
| innovation IC, dense: max \|z\| >= 6 | 5% | 0% |
| innovation IC, sparse: min p * lags < 0.001 | 0% | 0% |
| innovation IC, sparse: min p * lags < 1e-06 (default) | 0% | 0% |
| innovation IC, sparse: min p * lags < 1e-09 | 0% | 0% |
| innovation IC, sparse: min p * lags < 1e-12 | 0% | 0% |
| IC ceiling: max \|IC\| >= 0.03 | 33% | 0% |
| IC ceiling: max \|IC\| >= 0.04 | 52% | 0% |
| IC ceiling: max \|IC\| >= 0.05 (default) | 52% | 0% |
| IC ceiling: max \|IC\| >= 0.07 | 74% | 0% |
| IC ceiling: max \|IC\| >= 0.1 | 76% | 0% |
| smooth decay: z > 2 | 31% | 0% |
| smooth decay: z > 3 | 31% | 0% |
| smooth decay: z > 4 (default) | 31% | 0% |
| smooth decay: z > 5 | 40% | 0% |
| smooth decay: z > 6 | 57% | 0% |
| memory decay: z > 3 | 40% | 0% |
| memory decay: z > 4 | 45% | 0% |
| memory decay: z > 5 | 52% | 0% |
| memory decay: z > 6 (default) | 64% | 0% |
| memory decay: z > 8 | 76% | 0% |
