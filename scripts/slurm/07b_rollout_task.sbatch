#!/bin/bash
#SBATCH --job-name=qsymb-rollout
#SBATCH --output=runs/slurm/%x_%A_%a.out
#SBATCH --time=04:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --partition=caslake
#SBATCH --account=mpcs56430
#SBATCH --mail-type=END,FAIL
# One array task: runs its units (one line each of its task list) in parallel.
# Submitted by 07_rollouts.sh and 07c_retry.sh, which set --time, --cpus-per-task
# and --mem.
source scripts/slurm/env.sh
USAGE="usage: 07b_rollout_task.sbatch <densify dir> <mode> <states_per_run> <seeds> <horizon> <max_gates> <seed_shards> [offset]"
DST="${1:?$USAGE}"
MODE="${2:?$USAGE}"
STATES="${3:?$USAGE}"
SEEDS="${4:?$USAGE}"
HORIZON="${5:?$USAGE}"
MAX_GATES="${6:?$USAGE}"
SEED_SHARDS="${7:?$USAGE}"
# Index of this array's first task in tasks.txt, for campaigns split over several arrays.
OFFSET="${8:-0}"
LIST=$(sed -n "$((OFFSET + SLURM_ARRAY_TASK_ID + 1))p" "$DST/tasks.txt")
qsymb_exec_ro bash /project/scripts/slurm/rollout_units.sh "/project/$DST" "/project/$LIST" "$MODE" "$STATES" "$SEEDS" "$HORIZON" "$MAX_GATES" "$SEED_SHARDS"
