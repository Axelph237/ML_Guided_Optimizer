#!/bin/bash
# Submits a lookahead densify campaign over the run directories of a collection
# campaign: one build job, then an array of tasks. A unit is one Java process
# that labels one state of one run, and each task runs PER_TASK units (default
# 1) in parallel, with 2 CPUs and MEM_PER_UNIT GB (default 16) per unit. Small
# tasks start sooner on the shared partition. Measured peaks are 7 to 9 GB per
# unit, more for the largest circuits; rerun tasks that run out of memory with
# 07c_retry.sh. Modes:
#   stochastic  rollouts of the optimizer itself after every accepted match
#   reseed      the same rollouts, reseeded every iteration so arms share luck
#   tree        deterministic two-move lookahead (no long rules, fixed window);
#               seeds and horizon are ignored
# Run on a login node from the project root:
#   bash scripts/slurm/07_rollouts.sh <collect_name> <name> <mode> [states_per_run] [seeds] [horizon] [max_runs] [max_gates] [time] [seed_shards]
# Defaults: 4 states per run, 4 seeds, 10 iterations, every run, 5000 gates, 04:00:00 per task, one seed
# shard per seed (one seed per process).
# seed_shards splits each state's seeds over that many processes, so wall time
# shrinks with it while total CPU time stays the same. It must divide seeds;
# tree mode ignores it. At most MAX_PARALLEL tasks (default 1000) of each array
# run at once. Campaigns with more than MAX_ARRAY tasks (default 1000, Slurm's
# usual array limit) are submitted as several arrays, listed in arrays.txt.
# Example: PER_TASK=1 MEM_PER_UNIT=16 MAX_PARALLEL=1000 bash scripts/slurm/07_rollouts.sh ...
# Campaigns with the same collect_name, states_per_run, max_runs and max_gates
# label the same states, so modes can be compared state by state.
# Smoke test: bash scripts/slurm/07_rollouts.sh v1 rsmoke stochastic 1 2 5 5
set -euo pipefail
USAGE="usage: 07_rollouts.sh <collect_name> <name> <stochastic|reseed|tree> [states_per_run] [seeds] [horizon] [max_runs] [max_gates] [time] [seed_shards]"
SRC="runs/collect_${1:?$USAGE}"
DST="runs/densify_${2:?$USAGE}"
MODE="${3:?$USAGE}"
STATES="${4:-4}"
SEEDS="${5:-4}"
HORIZON="${6:-10}"
MAX_RUNS="${7:-0}"
MAX_GATES="${8:-5000}"
TIME="${9:-04:00:00}"
SEED_SHARDS="${10:-$SEEDS}"
case "$MODE" in stochastic|reseed|tree) ;; *) echo "FATAL: mode must be stochastic, reseed or tree" >&2; exit 1 ;; esac
[ "$MODE" != tree ] || SEED_SHARDS=1
[ $(( SEEDS % SEED_SHARDS )) -eq 0 ] || { echo "FATAL: seed_shards ($SEED_SHARDS) must divide seeds ($SEEDS)" >&2; exit 1; }
PER_TASK="${PER_TASK:-1}"
MEM_PER_UNIT="${MEM_PER_UNIT:-16}"
MAX_PARALLEL="${MAX_PARALLEL:-1000}"
MAX_ARRAY="${MAX_ARRAY:-1000}"
CPUS=$(( 2 * PER_TASK ))
MEM="$(( MEM_PER_UNIT * PER_TASK ))G"

[ -d "$SRC/logs" ] || { echo "FATAL: $SRC/logs not found" >&2; exit 1; }
[ ! -e "$DST" ] || { echo "FATAL: $DST already exists; pick a new name" >&2; exit 1; }
mkdir -p "$DST/tasks" runs/slurm

# Largest runs first, measured by states.jsonl bytes. With max_runs, take an
# evenly spaced subset so a smoke test still sees small and large circuits.
all=()
while read -r d; do all+=("$d"); done < <(for f in $(find "$SRC/logs" -name run.json); do
  d=$(dirname "$f"); echo "$(wc -c < "$d/states.jsonl") $d"; done | sort -rn | awk '{print $2}')
runs=()
if [ "$MAX_RUNS" -gt 0 ] && [ "$MAX_RUNS" -lt "${#all[@]}" ]; then
  for ((i = 0; i < MAX_RUNS; i++)); do runs+=("${all[$(( i * (${#all[@]} - 1) / (MAX_RUNS > 1 ? MAX_RUNS - 1 : 1) ))]}"); done
else
  runs=("${all[@]}")
fi

# One unit per (run, state shard, seed shard), dealt round-robin so each task
# mixes large and small runs.
units=()
for ((s = 0; s < STATES; s++)); do
  for ((k = 0; k < SEED_SHARDS; k++)); do
    for r in "${runs[@]}"; do units+=("$r $s $k"); done
  done
done
chunks=$(( (${#units[@]} + PER_TASK - 1) / PER_TASK ))
: > "$DST/tasks.txt"
for ((k = 0; k < chunks; k++)); do
  list="$DST/tasks/task${k}.txt"
  for ((i = k; i < ${#units[@]}; i += chunks)); do echo "${units[$i]}"; done > "$list"
  echo "$list" >> "$DST/tasks.txt"
done
printf 'source=%s\nmode=%s\nstates_per_run=%s\nseeds=%s\nseed_shards=%s\nhorizon=%s\nruns=%s\nmax_gates=%s\ntime=%s\nper_task=%s\nmem_per_unit=%s\nsubmitted=%s\nproject_commit=%s\nfork_commit=%s\n' \
  "$SRC" "$MODE" "$STATES" "$SEEDS" "$SEED_SHARDS" "$HORIZON" "${#runs[@]}" "$MAX_GATES" "$TIME" "$PER_TASK" "$MEM_PER_UNIT" "$(date -Iseconds)" "$(git rev-parse HEAD)" \
  "$(git -C third_party/qsymb rev-parse HEAD)" > "$DST/campaign.txt"

BUILD=$(sbatch --parsable scripts/slurm/05a_build_jar.sbatch "$DST")
: > "$DST/arrays.txt"
for ((offset = 0; offset < chunks; offset += MAX_ARRAY)); do
  n=$(( chunks - offset < MAX_ARRAY ? chunks - offset : MAX_ARRAY ))
  ARRAY=$(sbatch --parsable --dependency=afterok:"$BUILD" --array=0-$((n - 1))%"$MAX_PARALLEL" --time="$TIME" \
    --cpus-per-task="$CPUS" --mem="$MEM" \
    scripts/slurm/07b_rollout_task.sbatch "$DST" "$MODE" "$STATES" "$SEEDS" "$HORIZON" "$MAX_GATES" "$SEED_SHARDS" "$offset")
  echo "$ARRAY $offset" >> "$DST/arrays.txt"
done
echo "$MODE $DST: ${#runs[@]} runs, ${#units[@]} units in $chunks tasks of $CPUS CPUs and $MEM, build job $BUILD, arrays $(cut -d' ' -f1 "$DST/arrays.txt" | paste -sd' ' -)"
