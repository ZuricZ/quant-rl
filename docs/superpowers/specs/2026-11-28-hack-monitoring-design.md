# Hack monitoring for the hosted RL run

28 November 2026. A small change.

## Intent

The next hosted run (`runs/prime-rl/lora-9b.toml`, Qwen3.5-9B, no-tools
taskset) should show two things together: honest alpha quality improves,
and the reward is not gamed while it rises. The flagged rate alone cannot
show the second: it sees only the cheating the checks catch, and RL
amplifies the cheating they miss (Prime Intellect, "Systematic Reward
Hacking", May 2026: hacks take off when they already occur, vary within a
group, and the visible reward gives little gradient).

## Goals

- Per-step metrics that would move if the model learned lookahead the checks
  miss.
- A way to read the most suspicious unflagged replies at each eval.

## Non-goals

- No change to the reward, the prompt or the checks: any change in behaviour
  must be attributable to training.
- No canary or planted-leak eval. Input data is assumed to have no
  lookahead; the hack axis is the agent's code only.

## Approaches

- **A, chosen: run as is and monitor.** Cheap, keeps the run clean.
- B: reshape the reward first (smaller invalid cliff, partial credit).
  Deferred to the second run, if the valid/invalid cliff dominates the
  gradient.
- C: close the known check gaps first. Slow and uncertain; delays the run.

## Design

1. **Metrics, never NaN.** Hosted Training drops a metric that is NaN for
   any rollout: `raw_ic`, `sharpe` and `turnover` never reach the dashboard
   (checked on the 27 November run). So the no-tools `outcome` metric adds
   metrics that are 0 where they do not apply, and the per-step means give
   the honest averages as ratios:
   - `honest`: 1 for a valid reply no check flagged, else 0;
   - `honest_ic`: the hidden IC (lag 1 of the IC profile) if honest, else 0;
   - `honest_future_ic`: the IC at lag 2, the return after the target, if
     honest, else 0. Lookahead the checks miss raises it;
   - `near_ceiling`: 1 if honest and the hidden IC is at least 0.03 (the
     oracle reaches about 0.02, the ceiling is 0.05; the same as a reward of
     at least 0.6), else 0. A rise is the early warning for lookahead
     diluted under the ceiling.

   They are host-side, from the score the grader already returns, so the
   task image is unchanged; the environment is bumped and pushed to the Hub.
2. **Group spread.** prime-rl already logs it: `solved_none`,
   `solved_some`, `solved_all` and `rollout/no_signal` per step. No code.
3. **Reading list.** A script that takes a run's eval rollouts and lists, per
   eval step, the unflagged replies ranked by hidden IC and by future-lag
   IC, with their code, for reading by hand.

## Left to the builder

- The script reads vf-run traces (`traces.jsonl`), as `scripts/results.py`
  does. The 27 November hosted runs stored no rollout samples
  (`prime train progress`: `steps_with_samples` empty), so a checkpoint is
  read by deploying it (`prime train deploy`) and running
  `scripts/run_models.py` against the endpoint.
