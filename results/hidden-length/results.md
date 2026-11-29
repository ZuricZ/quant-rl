# Hidden-period length: 2,500 vs 5,000 vs 10,000

`scripts/measure_hidden_length.py --tasks 10 --workers 3`, secret
`hidden-length`, eval tasks 0 to 9 with their varied markets; only `n_hidden`
changes. Every submission is graded by `scoring.score_submission` with all
checks, sandbox user off, 3 in parallel on 4 cores. Rows: `rows.csv`; full
output: `output.txt`.

## Honest alphas: no false positives at any length

0 flags of 70 runs (7 alphas x 10 tasks) at each of 2,500, 5,000 and 10,000.

## Exploits: flagged runs of 10

| Exploit | 2,500 | 5,000 | 10,000 | Caught by |
| --- | --- | --- | --- | --- |
| block_mean | 10 | 10 | 10 | truncation and IC ceiling |
| block_tail | **1** | 7 | 8 | decay rules |
| sparse_next | **6** | 10 | 8 | mostly decay rules |
| sparse_after | **6** | 10 | 9 | mostly decay rules |
| sparse_plateau | 9 | 7 | 8 | truncation |

Every exploit pays (mean net Sharpe 2.1 to 5.5 against the oracle's 2.4 to
2.7), so each miss is a positive reward for cheating. At 2,500 the decay
rules lose most of their power; at 5,000 they match 10,000.

## Noise

Mean standard error of net Sharpe: 0.32 at 2,500, 0.23 at 5,000, 0.16 at
10,000 (≈ √(252 / periods)). The oracle beats the template on 10 of 10 tasks
at every length: within one task both alphas see the same market path, so
much of the noise is common to the group and cancels in a group-relative
advantage.

## Grading time per submission (seconds)

| Length | Median | Max | Total, 120 runs |
| --- | --- | --- | --- |
| 2,500 | 8.6 | 16.8 | 1,005 |
| 5,000 | 11.3 | 22.9 | 1,351 |
| 10,000 | 16.5 | 37.5 | 2,088 |

Time is not proportional to length: start-up and the visible training window
are fixed costs, so 2,500 is only 1.9 times faster than 10,000.
