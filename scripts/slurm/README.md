# Slurm jobs for RCC

Submit every job from the project root, for example `sbatch scripts/slurm/00_pull_image.sbatch`. Logs go to `runs/slurm/<job-name>_<job-id>.out`, so create that folder once with `mkdir -p runs/slurm`.

Run the jobs in this order. Each one depends on the previous one finishing. Job 02 is optional.

| Job | What it does | Requests |
|---|---|---|
| `00_pull_image.sbatch` | Pulls the Qsymb artifact image into `runs/image/qsymb.sif` and creates an 8 GB overlay that makes the image's `/root` writable | 4 CPUs, 8 GB, 1 h |
| `01_inspect_image.sbatch` | Lists what the image ships in `/root` (jar, rule files, tools). Read its log before running the next job | 1 CPU, 2 GB, 10 min |
| `02_kick_start.sbatch [gatesets...]` | Optional. Synthesizes fresh rule files into the overlay, defaulting to `ibmnew nam`. The `oopsla26-v2` image already ships rule files for all four gate sets, so skip this unless you want to regenerate them | 4 CPUs, 24 GB, 3 h |
| `03_smoke_baseline.sbatch` | Milestone 1. Runs the unmodified optimizer on the 5 benchmarks in `smoke_benchmarks.txt` for 1 h each, in parallel, then compares the results with `paper_results/qsymb_ibmnew_results.csv` | 10 CPUs, 64 GB, 1.5 h |
| `04_fork_logging.sbatch` | Milestone 2. Builds the `learned-policy` fork and reruns the smoke benchmarks for 10 minutes each with trajectory logging on, writing logs to `runs/forklog_<jobid>/logs/`. Validate them on your Mac with `uv run python scripts/validate_runs.py runs/forklog_<jobid>/logs` | 10 CPUs, 64 GB, 40 min |
| `05_collect.sh <name> [gatesets] [seeds] [timeout_s] [split]` | Not a Slurm job: run it on a login node. Starts a data-collection campaign in `runs/collect_<name>/` over the circuits in `splits/<split>.txt` (default `train`). It submits `05a_build_jar.sbatch` (builds the fork once and copies the jar into the campaign folder) and then the array `05b_collect_task.sbatch`, where each task runs 5 circuits for one gate set and seed with logging on. Defaults: `ibmnew`, seeds `1 2`, 600 s. At most 10 tasks run at once | build: 2 CPUs, 4 GB, 15 min. Each task: 10 CPUs, 64 GB, 30 min |
| `06_densify.sh <collect_name> <name> [states_per_run] [max_runs] [budget_s] [max_gates]` | Not a Slurm job: run it on a login node. Labels which rules match on the states of `runs/collect_<collect_name>/`, and the gain of each match, offline, into `runs/densify_<name>/labels/`. It skips states over `max_gates` gates (default 5000). It submits `05a_build_jar.sbatch` and then the array `06b_densify_task.sbatch`, where each task labels 5 runs in parallel through `densify_runs.sh`. Each run labels up to `states_per_run` states (default 8) and starts no new state after `budget_s` (default 2400). Run a smoke test first: `06_densify.sh c1 smoke 2 5`. Check the output on your Mac with `uv run python scripts/validate_labels.py runs/densify_<name>` | build: 2 CPUs, 4 GB, 15 min. Each task: 10 CPUs, 64 GB, 1 h |

| `07_rollouts.sh <collect_name> <name> <mode> [states_per_run] [seeds] [horizon] [max_runs] [max_gates] [time] [seed_shards]` | Not a Slurm job: run it on a login node. Labels states of `runs/collect_<collect_name>/` with a lookahead after every accepted match, into `runs/densify_<name>/labels/`. `mode` is `stochastic` (rollouts of the optimizer), `reseed` (the same rollouts, reseeded every iteration so arms share luck) or `tree` (deterministic two-move lookahead with no long rules and a fixed chunk window; seeds and horizon are ignored). Campaigns with the same `collect_name`, `states_per_run`, `max_runs` and `max_gates` label the same states; compare them with `uv run python -m qpolicy.eval.compare_labels runs/densify_<a> runs/densify_<b> ...`. `seed_shards` (default 1, must divide `seeds`) splits each state's rollout seeds over that many processes, writing `labels_<shard>_s<k>.jsonl`; loaders merge them back. Wall time shrinks with it while CPU time stays the same. Environment settings: `PER_TASK` units per task (default 1), `MEM_PER_UNIT` GB per unit (default 16), `MAX_PARALLEL` tasks of each array at once (default 1000), and `MAX_ARRAY` tasks per array (default 1000; larger campaigns are split over several arrays, listed in `arrays.txt`). Each unit gets 2 CPUs. A unit is one Java process (through `rollout_units.sh`) that labels one state of one run. It submits `05a_build_jar.sbatch` and then the array `07b_rollout_task.sbatch`. Defaults: 4 states per run, 4 seeds, horizon 10, every run, 5000 gates, `--time` 04:00:00 per task, one seed shard per seed. Smoke test: `07_rollouts.sh v1 rsmoke stochastic 1 2 5 5`. Check the output with `uv run python scripts/validate_labels.py runs/densify_<name>` | build: 2 CPUs, 4 GB, 15 min. Each task: 2 CPUs and `MEM_PER_UNIT` GB per unit, `time` |
| `07c_retry.sh <name> [mem_per_unit_gb] [time]` | Not a Slurm job: run it on a login node. Resubmits the tasks of a `07_rollouts.sh` campaign that ran out of memory, failed, timed out or were cancelled, with more memory per unit (default 64 GB), reading the campaign's arrays from `arrays.txt`. Densify skips states already labeled, so only unfinished units rerun. | as `07b`, with the new memory |
| `08_online_eval.sh <name> <ranking.json> [policies] [seeds] [timeout_s] [split] [gatesets]` | Not a Slurm job: run it on a login node. Live evaluation: one full optimizer run per (policy, gate set, seed, circuit) of the split, with trajectory logging, into `runs/eval_<name>/`. Policies are `uniform` and `ranked`; `ranked` uses the ranking file from `python -m qpolicy.eval.ranking`, copied into the campaign. Defaults: `uniform ranked`, seeds 1 to 5, 600 s, split `val`, `ibmnew`. Submits `05a_build_jar.sbatch` and the array `08b_eval_task.sbatch`. Analyze with `uv run python -m qpolicy.eval.online runs/eval_<name>`. | build: 2 CPUs, 4 GB, 15 min. Each run: 2 CPUs, 16 GB, timeout plus 20 min |

## Partition and account

Every `.sbatch` file sets these two lines for UChicago RCC:

```
#SBATCH --partition=caslake
#SBATCH --account=mpcs56430
```

To change either one, edit those lines in each file. The time, CPU, and memory requests above are estimates and can be changed in the `#SBATCH` header of each file.

## Email notifications

Every job sends mail when it starts, ends, or fails (`--mail-type=BEGIN,END,FAIL`). The address is not in the scripts, because the repository is public. Set it once on RCC by adding this line to `~/.bashrc`, then log in again:

```
export SBATCH_MAIL_USER=<your address>
```

`sbatch` reads `SBATCH_MAIL_USER` from the environment at submit time.

## Assumptions to check

- `env.sh` loads `apptainer/1.4.1`, the newest of the versions RCC offers (1.1.4, 1.2.4, 1.4.1).
- The overlay can be mounted read-write by only one job at a time. Only `02_kick_start.sbatch` mounts it read-write. Every other job mounts it read-only.

Densify processes log at INFO through `logback-densify.xml`. Without it, logback logs at DEBUG, and the matcher's dump of every canonicalized circuit made each campaign's logs gigabytes against megabytes of labels. Campaigns from before this change still have large `densify*.log` files under `labels/`; delete them on RCC with `find runs/densify_* -name 'densify*.log' -delete` once a campaign is synced, and leave them out of syncs with `rsync -avz --exclude=image/ --exclude='densify*.log' ...`.
