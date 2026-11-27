#!/bin/bash
#SBATCH --job-name=qsymb-rollout
#SBATCH --output=runs/slurm/%x_%A_%a.out
#SBATCH --time=12:00:00
#SBATCH --cpus-per-task=10
#SBATCH --mem=96G
#SBATCH --partition=caslake
#SBATCH --account=mpcs56430
#SBATCH --mail-type=END,FAIL
# One array task: runs up to 5 rollout units in parallel. 07_rollouts.sh
# overrides --time. Submitted by 07_rollouts.sh.
source scripts/slurm/env.sh
USAGE="usage: 07b_rollout_task.sbatch <densify dir> <states_per_run> <seeds> <horizon> <max_gates>"
DST="${1:?$USAGE}"
STATES="${2:?$USAGE}"
SEEDS="${3:?$USAGE}"
HORIZON="${4:?$USAGE}"
MAX_GATES="${5:?$USAGE}"
LIST=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$DST/tasks.txt")
qsymb_exec_ro bash /project/scripts/slurm/rollout_units.sh "/project/$DST" "/project/$LIST" "$STATES" "$SEEDS" "$HORIZON" "$MAX_GATES"
