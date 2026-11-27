#!/bin/bash
# Submits a data-collection campaign: one build job, then an array of
# optimizer runs over one split's circuits with trajectory logging.
# Run on a login node from the project root:
#   bash scripts/slurm/05_collect.sh <name> [gatesets] [seeds] [timeout_s] [split]
# Defaults: gatesets "ibmnew", seeds "1 2", timeout 600, split train.
# Example: bash scripts/slurm/05_collect.sh c1 "ibmnew nam" "1 2 3"
set -euo pipefail
NAME="${1:?usage: 05_collect.sh <name> [gatesets] [seeds] [timeout_s] [split]}"
GATESETS="${2:-ibmnew}"
SEEDS="${3:-1 2}"
TIMEOUT_S="${4:-600}"
SPLIT="${5:-train}"
[ -f "splits/$SPLIT.txt" ] || { echo "FATAL: splits/$SPLIT.txt not found" >&2; exit 1; }
PER_TASK=5
MAX_PARALLEL=10

CAMPAIGN="runs/collect_${NAME}"
[ ! -e "$CAMPAIGN" ] || { echo "FATAL: $CAMPAIGN already exists; pick a new name" >&2; exit 1; }
mkdir -p "$CAMPAIGN/tasks" runs/slurm

# Spread circuits round-robin by size so every task gets a mix of small and large ones.
: > "$CAMPAIGN/tasks.txt"
for gs in $GATESETS; do
  case "$gs" in
    ibmnew) dir=benchmarks/qsymb_benchmarks/ibmnew ;;
    nam) dir=benchmarks/qsymb_benchmarks/nam_rz ;;
    *) echo "FATAL: unknown gateset $gs" >&2; exit 1 ;;
  esac
  sorted=()
  while read -r b; do sorted+=("$b"); done < <(while read -r b; do echo "$(wc -l < "$dir/$b.qasm") $b"; done < "splits/$SPLIT.txt" | sort -rn | awk '{print $2}')
  chunks=$(( (${#sorted[@]} + PER_TASK - 1) / PER_TASK ))
  for seed in $SEEDS; do
    for ((k = 0; k < chunks; k++)); do
      list="$CAMPAIGN/tasks/${gs}_s${seed}_${k}.txt"
      for ((i = k; i < ${#sorted[@]}; i += chunks)); do echo "${sorted[$i]}"; done > "$list"
      echo "$gs $seed $k $list" >> "$CAMPAIGN/tasks.txt"
    done
  done
done
NTASKS=$(wc -l < "$CAMPAIGN/tasks.txt")
printf 'gatesets=%s\nseeds=%s\ntimeout_s=%s\nsplit=%s\nsubmitted=%s\nproject_commit=%s\nfork_commit=%s\n' \
  "$GATESETS" "$SEEDS" "$TIMEOUT_S" "$SPLIT" "$(date -Iseconds)" "$(git rev-parse HEAD)" \
  "$(git -C third_party/qsymb rev-parse HEAD)" > "$CAMPAIGN/campaign.txt"

BUILD=$(sbatch --parsable scripts/slurm/05a_build_jar.sbatch "$CAMPAIGN")
ARRAY=$(sbatch --parsable --dependency=afterok:"$BUILD" --array=0-$((NTASKS - 1))%"$MAX_PARALLEL" \
  scripts/slurm/05b_collect_task.sbatch "$CAMPAIGN" "$TIMEOUT_S")
echo "campaign $CAMPAIGN: $NTASKS tasks of up to $PER_TASK circuits, build job $BUILD, array job $ARRAY"
