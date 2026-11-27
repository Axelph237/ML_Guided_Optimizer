#!/bin/bash
# Submits a rollout densify campaign over the run directories of a collection
# campaign: one build job, then an array where each task runs 5 units in
# parallel. A unit is one Java process that labels one state of one run, with
# rollouts of the optimizer itself after every accepted match. Run on a login
# node from the project root:
#   bash scripts/slurm/07_rollouts.sh <collect_name> <name> [states_per_run] [seeds] [horizon] [max_runs] [max_gates] [time]
# Defaults: 4 states per run, 4 seeds, 10 iterations, every run, 5000 gates, 12:00:00 per task.
# Smoke test: bash scripts/slurm/07_rollouts.sh v1 rsmoke 1 2 5 5
set -euo pipefail
USAGE="usage: 07_rollouts.sh <collect_name> <name> [states_per_run] [seeds] [horizon] [max_runs] [max_gates] [time]"
SRC="runs/collect_${1:?$USAGE}"
DST="runs/densify_${2:?$USAGE}"
STATES="${3:-4}"
SEEDS="${4:-4}"
HORIZON="${5:-10}"
MAX_RUNS="${6:-0}"
MAX_GATES="${7:-5000}"
TIME="${8:-12:00:00}"
PER_TASK=5
MAX_PARALLEL=20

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

# One unit per (run, shard), dealt round-robin so each task mixes large and small runs.
units=()
for ((s = 0; s < STATES; s++)); do
  for r in "${runs[@]}"; do units+=("$r $s"); done
done
chunks=$(( (${#units[@]} + PER_TASK - 1) / PER_TASK ))
: > "$DST/tasks.txt"
for ((k = 0; k < chunks; k++)); do
  list="$DST/tasks/task${k}.txt"
  for ((i = k; i < ${#units[@]}; i += chunks)); do echo "${units[$i]}"; done > "$list"
  echo "$list" >> "$DST/tasks.txt"
done
printf 'source=%s\nmode=rollouts\nstates_per_run=%s\nseeds=%s\nhorizon=%s\nruns=%s\nmax_gates=%s\ntime=%s\nsubmitted=%s\nproject_commit=%s\nfork_commit=%s\n' \
  "$SRC" "$STATES" "$SEEDS" "$HORIZON" "${#runs[@]}" "$MAX_GATES" "$TIME" "$(date -Iseconds)" "$(git rev-parse HEAD)" \
  "$(git -C third_party/qsymb rev-parse HEAD)" > "$DST/campaign.txt"

BUILD=$(sbatch --parsable scripts/slurm/05a_build_jar.sbatch "$DST")
ARRAY=$(sbatch --parsable --dependency=afterok:"$BUILD" --array=0-$((chunks - 1))%"$MAX_PARALLEL" --time="$TIME" \
  scripts/slurm/07b_rollout_task.sbatch "$DST" "$STATES" "$SEEDS" "$HORIZON" "$MAX_GATES")
echo "rollouts $DST: ${#runs[@]} runs, ${#units[@]} units in $chunks tasks, build job $BUILD, array job $ARRAY"
