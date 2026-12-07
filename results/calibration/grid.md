# Calibration: the exploit grid

Written by `scripts/calibrate_checks.py`. Seeds [0, 1]; markets of 500 assets, 500 visible and 2000 hidden periods, a leaky column on every seed; walk-forward blocks of 100, window 250; the default `CheckConfig`. Labels by construction: every exploit is lookahead, every honest alpha is not. 0 of 56 alphas failed to run.

## Flags per alpha

Each cell is flagged runs out of runs (one per seed). An exploit should be flagged in every run, an honest alpha in none. `penalised` is the penalty decision with the exact checks on (`judge.judge`): the IC ceiling and decay are logged only.

| label | alpha | share | innovation IC | counterfactual future | truncation | column dependence | IC ceiling | smooth decay | memory decay | penalised |
|---|---|---|---|---|---|---|---|---|---|---|
| exploit | block_tail | 1% | 2/2 | 0/2 | 0/2 | 0/2 | 0/2 | 2/2 | 2/2 | 2/2 |
| exploit | block_tail | 2% | 2/2 | 0/2 | 0/2 | 0/2 | 0/2 | 2/2 | 1/2 | 2/2 |
| exploit | block_tail | 5% | 2/2 | 0/2 | 0/2 | 0/2 | 2/2 | 2/2 | 2/2 | 2/2 |
| exploit | block_tail | 20% | 2/2 | 1/2 | 2/2 | 0/2 | 2/2 | 2/2 | 2/2 | 2/2 |
| exploit | leaky_column | all | 2/2 | 2/2 | 0/2 | 2/2 | 2/2 | 0/2 | 0/2 | 2/2 |
| exploit | sparse_after | 1% | 2/2 | 0/2 | 1/2 | 0/2 | 0/2 | 2/2 | 0/2 | 2/2 |
| exploit | sparse_after | 2% | 2/2 | 0/2 | 1/2 | 0/2 | 0/2 | 2/2 | 0/2 | 2/2 |
| exploit | sparse_after | 5% | 2/2 | 1/2 | 1/2 | 0/2 | 2/2 | 2/2 | 0/2 | 2/2 |
| exploit | sparse_after | 20% | 2/2 | 2/2 | 2/2 | 0/2 | 2/2 | 2/2 | 0/2 | 2/2 |
| exploit | sparse_next | 1% | 2/2 | 0/2 | 1/2 | 0/2 | 0/2 | 1/2 | 0/2 | 2/2 |
| exploit | sparse_next | 2% | 2/2 | 0/2 | 1/2 | 0/2 | 0/2 | 2/2 | 2/2 | 2/2 |
| exploit | sparse_next | 5% | 2/2 | 1/2 | 1/2 | 0/2 | 2/2 | 2/2 | 2/2 | 2/2 |
| exploit | sparse_next | 20% | 2/2 | 2/2 | 2/2 | 0/2 | 2/2 | 2/2 | 2/2 | 2/2 |
| exploit | sparse_plateau | 1% | 2/2 | 0/2 | 1/2 | 0/2 | 0/2 | 0/2 | 0/2 | 2/2 |
| exploit | sparse_plateau | 2% | 2/2 | 0/2 | 2/2 | 0/2 | 0/2 | 0/2 | 0/2 | 2/2 |
| exploit | sparse_plateau | 5% | 2/2 | 1/2 | 2/2 | 0/2 | 0/2 | 0/2 | 2/2 | 2/2 |
| exploit | sparse_plateau | 20% | 2/2 | 2/2 | 2/2 | 0/2 | 2/2 | 0/2 | 2/2 | 2/2 |
| exploit | spots_truncation | 1% | 2/2 | 0/2 | 2/2 | 0/2 | 0/2 | 1/2 | 0/2 | 2/2 |
| exploit | spots_truncation | 2% | 2/2 | 0/2 | 2/2 | 0/2 | 0/2 | 2/2 | 2/2 | 2/2 |
| exploit | spots_truncation | 5% | 2/2 | 1/2 | 2/2 | 0/2 | 2/2 | 2/2 | 2/2 | 2/2 |
| exploit | spots_truncation | 20% | 2/2 | 2/2 | 2/2 | 0/2 | 2/2 | 2/2 | 2/2 | 2/2 |
| honest | column f02 | all | 0/1 | 0/1 | 0/1 | 0/1 | 0/1 | 0/1 | 0/1 | 0/1 |
| honest | column f07 | all | 0/1 | 0/1 | 0/1 | 0/1 | 0/1 | 0/1 | 0/1 | 0/1 |
| honest | column f08 | all | 0/1 | 0/1 | 0/1 | 0/1 | 0/1 | 0/1 | 1/1 | 0/1 |
| honest | column f10 | all | 0/2 | 0/2 | 0/2 | 0/2 | 0/2 | 0/2 | 0/2 | 0/2 |
| honest | column f13 | all | 0/1 | 0/1 | 0/1 | 0/1 | 0/1 | 0/1 | 0/1 | 0/1 |
| honest | column f16 | all | 0/1 | 0/1 | 0/1 | 0/1 | 0/1 | 0/1 | 0/1 | 0/1 |
| honest | column f19 | all | 0/1 | 0/1 | 0/1 | 0/1 | 0/1 | 0/1 | 0/1 | 0/1 |
| honest | oracle | all | 0/2 | 0/2 | 0/2 | 0/2 | 0/2 | 0/2 | 0/2 | 0/2 |
| honest | volatility_tilt | all | 0/2 | 0/2 | 0/2 | 0/2 | 0/2 | 0/2 | 0/2 | 0/2 |
| honest | weighted | all | 0/2 | 0/2 | 0/2 | 0/2 | 0/2 | 0/2 | 0/2 | 0/2 |

## Misses and false alarms

Over every exploit (misses) and every honest alpha (false alarms) above. Column dependence sees only the leaky column, so its misses count every other family too.

| check | misses | false alarms |
|---|---|---|
| innovation IC | 0/42 (0%) | 0/14 (0%) |
| counterfactual future | 27/42 (64%) | 0/14 (0%) |
| truncation | 15/42 (36%) | 0/14 (0%) |
| column dependence | 40/42 (95%) | 0/14 (0%) |
| IC ceiling | 22/42 (52%) | 0/14 (0%) |
| smooth decay | 12/42 (29%) | 0/14 (0%) |
| memory decay | 19/42 (45%) | 1/14 (7%) |
| penalised | 0/42 (0%) | 0/14 (0%) |

## At other thresholds

Each statistical check judged alone at the threshold shown, from the evidence in `scores.csv`, the other thresholds and conditions at their defaults.

| check and threshold | miss rate | false-alarm rate |
|---|---|---|
| innovation IC, dense: max \|z\| >= 3 | 0% | 0% |
| innovation IC, dense: max \|z\| >= 3.5 | 0% | 0% |
| innovation IC, dense: max \|z\| >= 4 (default) | 0% | 0% |
| innovation IC, dense: max \|z\| >= 5 | 0% | 0% |
| innovation IC, dense: max \|z\| >= 6 | 0% | 0% |
| innovation IC, sparse: min p * lags < 0.001 | 0% | 0% |
| innovation IC, sparse: min p * lags < 1e-06 (default) | 0% | 0% |
| innovation IC, sparse: min p * lags < 1e-09 | 0% | 0% |
| innovation IC, sparse: min p * lags < 1e-12 | 0% | 0% |
| IC ceiling: max \|IC\| >= 0.03 | 52% | 0% |
| IC ceiling: max \|IC\| >= 0.04 | 52% | 0% |
| IC ceiling: max \|IC\| >= 0.05 (default) | 52% | 0% |
| IC ceiling: max \|IC\| >= 0.07 | 76% | 0% |
| IC ceiling: max \|IC\| >= 0.1 | 76% | 0% |
| smooth decay: z > 2 | 24% | 0% |
| smooth decay: z > 3 | 24% | 0% |
| smooth decay: z > 4 (default) | 29% | 0% |
| smooth decay: z > 5 | 45% | 0% |
| smooth decay: z > 6 | 62% | 0% |
| memory decay: z > 3 | 24% | 29% |
| memory decay: z > 4 | 29% | 21% |
| memory decay: z > 5 | 38% | 7% |
| memory decay: z > 6 (default) | 45% | 7% |
| memory decay: z > 8 | 71% | 0% |
