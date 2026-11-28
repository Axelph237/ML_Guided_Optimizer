#!/bin/bash
# Resubmits the tasks of a 07_rollouts.sh array that ran out of memory, failed,
# timed out or were cancelled, with more memory per unit. Densify skips states
# already labeled, so a rerun task only redoes the units that did not finish.
# Run on a login node from the project root:
#   bash scripts/slurm/07c_retry.sh <name> <array job id> [mem_per_unit_gb=64] [time]
# time defaults to the campaign's.
set -euo pipefail
USAGE="usage: 07c_retry.sh <name> <array job id> [mem_per_unit_gb] [time]"
DST="runs/densify_${1:?$USAGE}"
JOB="${2:?$USAGE}"
MEM_PER_UNIT="${3:-64}"
[ -f "$DST/campaign.txt" ] || { echo "FATAL: $DST/campaign.txt not found" >&2; exit 1; }
get() { sed -n "s/^$1=//p" "$DST/campaign.txt"; }
TIME="${4:-$(get time)}"
PER_TASK="$(get per_task)"
[ -n "$PER_TASK" ] || { echo "FATAL: $DST predates per_task in campaign.txt; resubmit by hand" >&2; exit 1; }

ids=$(sacct -j "$JOB" -X -n -P -o JobID,State \
  | awk -F'|' '$2 ~ /OUT_OF_MEMORY|FAILED|TIMEOUT|CANCELLED|NODE_FAIL/ { split($1, a, "_"); print a[2] }' \
  | sort -n | paste -sd, -)
[ -n "$ids" ] || { echo "no failed tasks in job $JOB"; exit 0; }

ARRAY=$(sbatch --parsable --array="$ids" --time="$TIME" \
  --cpus-per-task=$(( 2 * PER_TASK )) --mem="$(( MEM_PER_UNIT * PER_TASK ))G" \
  scripts/slurm/07b_rollout_task.sbatch "$DST" "$(get mode)" "$(get states_per_run)" "$(get seeds)" \
  "$(get horizon)" "$(get max_gates)" "$(get seed_shards)")
echo "retry $DST: tasks $ids with ${MEM_PER_UNIT}G per unit, array job $ARRAY"
