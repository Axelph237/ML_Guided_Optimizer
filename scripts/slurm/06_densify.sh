#!/bin/bash
# Submits a densify campaign over the run directories of a collection
# campaign: one build job, then an array where each task labels up to 5 runs
# in parallel. Labels record which rules match and each match's gain
# (Densify -gain). Run on a login node from the project root:
#   bash scripts/slurm/06_densify.sh <collect_name> <name> [states_per_run] [max_runs] [budget_s] [max_gates]
# Defaults: 8 states per run, every run, 2400 s per run, states up to 5000 gates.
# Smoke test: bash scripts/slurm/06_densify.sh c1 smoke 2 5
set -euo pipefail
USAGE="usage: 06_densify.sh <collect_name> <name> [states_per_run] [max_runs] [budget_s] [max_gates]"
SRC="runs/collect_${1:?$USAGE}"
DST="runs/densify_${2:?$USAGE}"
STATES="${3:-8}"
MAX_RUNS="${4:-0}"
BUDGET_S="${5:-2400}"
MAX_GATES="${6:-5000}"
PER_TASK=5
MAX_PARALLEL=10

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

chunks=$(( (${#runs[@]} + PER_TASK - 1) / PER_TASK ))
: > "$DST/tasks.txt"
for ((k = 0; k < chunks; k++)); do
  list="$DST/tasks/task${k}.txt"
  for ((i = k; i < ${#runs[@]}; i += chunks)); do echo "${runs[$i]}"; done > "$list"
  echo "$list" >> "$DST/tasks.txt"
done
printf 'source=%s\nstates_per_run=%s\nruns=%s\nbudget_s=%s\nmax_gates=%s\nsubmitted=%s\nproject_commit=%s\nfork_commit=%s\n' \
  "$SRC" "$STATES" "${#runs[@]}" "$BUDGET_S" "$MAX_GATES" "$(date -Iseconds)" "$(git rev-parse HEAD)" \
  "$(git -C third_party/qsymb rev-parse HEAD)" > "$DST/campaign.txt"

BUILD=$(sbatch --parsable scripts/slurm/05a_build_jar.sbatch "$DST")
ARRAY=$(sbatch --parsable --dependency=afterok:"$BUILD" --array=0-$((chunks - 1))%"$MAX_PARALLEL" \
  scripts/slurm/06b_densify_task.sbatch "$DST" "$STATES" "$BUDGET_S" "$MAX_GATES")
echo "densify $DST: ${#runs[@]} runs in $chunks tasks, build job $BUILD, array job $ARRAY"
