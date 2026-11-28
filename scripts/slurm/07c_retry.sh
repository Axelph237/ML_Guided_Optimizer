#!/bin/bash
# Resubmits the tasks of a 07_rollouts.sh campaign that ran out of memory,
# failed, timed out or were cancelled, with more memory per unit. Reads the
# campaign's arrays from arrays.txt. Densify skips states already labeled, so a
# rerun task only redoes the units that did not finish. Run on a login node
# from the project root:
#   bash scripts/slurm/07c_retry.sh <name> [mem_per_unit_gb=64] [time]
# time defaults to the campaign's.
set -euo pipefail
USAGE="usage: 07c_retry.sh <name> [mem_per_unit_gb] [time]"
DST="runs/densify_${1:?$USAGE}"
MEM_PER_UNIT="${2:-64}"
[ -f "$DST/campaign.txt" ] || { echo "FATAL: $DST/campaign.txt not found" >&2; exit 1; }
[ -f "$DST/arrays.txt" ] || { echo "FATAL: $DST/arrays.txt not found; this campaign predates it" >&2; exit 1; }
get() { sed -n "s/^$1=//p" "$DST/campaign.txt"; }
TIME="${3:-$(get time)}"
PER_TASK="$(get per_task)"

: > "$DST/arrays.retry.txt"
while read -r job offset; do
  ids=$(sacct -j "$job" -X -n -P -o JobID,State \
    | awk -F'|' '$2 ~ /OUT_OF_MEMORY|FAILED|TIMEOUT|CANCELLED|NODE_FAIL/ { split($1, a, "_"); print a[2] }' \
    | sort -n | paste -sd, -)
  [ -n "$ids" ] || continue
  ARRAY=$(sbatch --parsable --array="$ids" --time="$TIME" \
    --cpus-per-task=$(( 2 * PER_TASK )) --mem="$(( MEM_PER_UNIT * PER_TASK ))G" \
    scripts/slurm/07b_rollout_task.sbatch "$DST" "$(get mode)" "$(get states_per_run)" "$(get seeds)" \
    "$(get horizon)" "$(get max_gates)" "$(get seed_shards)" "$offset")
  echo "$ARRAY $offset" >> "$DST/arrays.retry.txt"
  echo "retry $DST: array $job tasks $ids with ${MEM_PER_UNIT}G per unit, array job $ARRAY"
done < "$DST/arrays.txt"
[ -s "$DST/arrays.retry.txt" ] || echo "no failed tasks in $DST"
