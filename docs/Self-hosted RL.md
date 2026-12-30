# Self-hosted RL

The 35B LoRA run of `runs/prime-rl/lora-35b-economic.toml`, on one rented
2-GPU machine instead of Prime Hosted Training. Rollouts run in Docker on the
machine's own CPUs, so there is no sandbox bill. On Hosted, sandboxes were
about 60% of a rollout's cost (about $0.026 of about $0.04, measured from the
wallet on 23 December 2026).

First run on 23 December 2026, on a JarvisLabs VM with 2 RTX PRO 6000 (96 GB)
and 56 vCPUs. The trainer peaked at 86 GB, and a checkpoint takes 73 GB.

## Files

- `runs/prime-rl/selfhosted/lora-35b-economic.toml`: the hosted config with
  the taskset from this checkout, Docker rollouts on the local image, and 40
  episodes in flight. Its header lists every difference.
- `scripts/selfhost/setup.sh`: prime-rl at ae84c92, this taskset installed
  into its environment, and the task image built.
- `scripts/selfhost/launch.sh`: starts `uv run rl` in the background under a
  fixed run name, so `--resume` can find it.
- `scripts/selfhost/guard.py`: started by `launch.sh`, pauses the VM when the
  run is over (below).
- `scripts/selfhost/prime-rl-lora-init.patch`: the fix for prime-rl issue
  4740, applied by `setup.sh`. Without it, `offload = "full"` leaves the
  adapter near zero and nothing trains: the run of 23 December 2026 was lost
  to it.
- `scripts/selfhost/prime-rl-start-adapter.patch`: with
  `PRIME_RL_START_ADAPTER=<directory>`, a new run starts from a saved adapter
  (`broadcasts/step_N`, 1.3 GB) with a fresh optimizer, so moving to another
  machine does not need the 73 GB checkpoint. One trainer GPU only.
- `scripts/selfhost/boot.sh`: for a spot VM's startup script, resumes the
  run after the machine restarts.

## The machine

- **GPUs:** 2 cards of 96 GB or more: one for the trainer, one for vLLM. The
  trainer holds the bf16 35B (about 70 GB) plus a 40k-token sample's
  activations. An 80 GB H100 or A100 would likely run out of memory.
- **CPUs and RAM:** 32 vCPUs or more, since each tool call gets 2 cores
  (`taskset.RESOURCES`), and 128 GB of RAM or more, since full offload keeps
  the adapters' fp32 masters and AdamW state in CPU memory. With fewer cores,
  lower `max_inflight`.
- **Docker** must run on the machine. JarvisLabs' container Instances have no
  Docker, so use its VM product, whose template has Docker and root.
- **Disk:** about 150 GB.

Prices are not settled. JarvisLabs lists the H200 (141 GB) at $4.59 an hour
on demand, so 2 cards cost $9.18 an hour, against $7.78 on Hosted. That is
still cheaper overall without the sandboxes: about $18 for a 2-hour run
against about $40. Third-party trackers list an RTX PRO 6000 at JarvisLabs
for $1.15 or $2.19 an hour, unconfirmed; Vast.ai has it at about $1–2. Check
the live price before renting. Spot instances are cheaper but can be taken
back mid-run: checkpoints every 10 steps let `--resume` lose at most 10 steps.

## Run

On the VM, save a JarvisLabs API key (it is not shown as you paste it), then
set the machine up:

```bash
read -rsp 'JarvisLabs API key: ' K && (umask 077; printf %s "$K" >~/.jl_key); unset K
git clone https://github.com/ZuricZ/quant-rl.git && cd quant-rl
scripts/selfhost/setup.sh
```

`launch.sh` starts `guard.py`, which pauses the VM

- 5 minutes after the run ends or crashes,
- right after step 1 if the adapter is not training, and
- after 90 minutes without a new training step.

A paused VM still bills its disk, so destroy it once you have copied what you
need. The guard logs to `outputs/selfhosted-rl/guard.log`. On another
provider's machine, set `GUARD=off` for both scripts and stop it yourself.
To see the pause work, run `python3 scripts/selfhost/guard.py pause`.

Then check with 2 steps first. The check takes about half an hour of the
machine, mostly model download and startup. prime-rl also runs the 60-rollout
eval after the last step, whatever `interval` says; stop the run then to
skip it. Before the full run, read a few rollouts under
`monitors/file/traces/` and check that the tools return results, not errors.

```bash
export QUANT_RESEARCH_SECRET=calibration
scripts/selfhost/launch.sh --max-steps 2
```

If it ran, launch the full run:

```bash
RUN=lora-35b-economic-full scripts/selfhost/launch.sh
```

If the run stops, resume it from its latest checkpoint:

```bash
RUN=lora-35b-economic-full scripts/selfhost/launch.sh --resume
```

On a spot machine, `scripts/selfhost/boot.sh` resumes the run after the
machine is cut off and started again. Set the VM's startup script to

```bash
/home/<user>/quant-rl/scripts/selfhost/boot.sh /home/<user>/quant-rl
```

and opt the run in once it has started:

```bash
touch outputs/selfhosted-rl/lora-35b-economic-full.autoresume
```

It resumes only an opted-in run that has a checkpoint and has not reached
step 30, and logs to `outputs/selfhosted-rl/boot.log`. Prime-rl saves no
checkpoint before step 10, so a cut before then means launching again.

Logs and checkpoints are under `outputs/selfhosted-rl/<run name>/`. That
directory is on the VM's disk: copy what you want to keep, such as the last
checkpoint's adapter and the logs, before you terminate the machine.

## Evaluate a saved adapter

`scripts/selfhost/eval.sh` compares the untrained model with one adapter on the
60 eval tasks, 2 rollouts each, with the training budgets. It needs one 96 GB
card, not two, and about 150 GB of disk. One vLLM server
(`runs/prime-rl/selfhosted/serve-35b-eval.toml`) holds both models, and prime-rl's
`eval` runs `eval-35b-economic.toml` four times, 60 rollouts each, alternating
the models.

On the VM, save the JarvisLabs key as [above](#run), then:

```bash
git clone -b claude/training-report https://github.com/ZuricZ/quant-rl.git
```

```bash
cd quant-rl && scripts/selfhost/setup.sh
```

From your computer, copy the adapter: the directory that holds
`adapter_config.json` and `adapter_model.safetensors`.

```bash
scp -r <adapter directory> <user>@<vm>:step17
```

Then on the VM:

```bash
export QUANT_RESEARCH_SECRET=calibration
```

```bash
mkdir -p outputs && nohup scripts/selfhost/eval.sh ~/step17 >outputs/eval.log 2>&1 &
```

```bash
tail -f outputs/eval.log
```

The VM pauses itself at the end, and also after an error. If a spot VM is cut
off, start it and run the `export` and `nohup` lines again: finished rollouts are
kept. When it is done, start the VM, copy the results, and destroy it, since a
paused VM still bills its disk:

```bash
scp -r <user>@<vm>:quant-rl/outputs/selfhosted-eval .
```
