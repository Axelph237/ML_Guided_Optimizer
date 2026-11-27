#!/bin/bash
#SBATCH --job-name=qsymb-densify
#SBATCH --output=runs/slurm/%x_%A_%a.out
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=10
#SBATCH --mem=64G
#SBATCH --partition=caslake
#SBATCH --account=mpcs56430
#SBATCH --mail-type=END,FAIL
# One array task: labels up to 5 run directories in parallel. Each run stops
# starting new states after budget_s, so keep budget_s well under --time.
# Submitted by 06_densify.sh.
source scripts/slurm/env.sh
USAGE="usage: 06b_densify_task.sbatch <densify dir> <states_per_run> <budget_s> <max_gates>"
DST="${1:?$USAGE}"
STATES="${2:?$USAGE}"
BUDGET_S="${3:?$USAGE}"
MAX_GATES="${4:?$USAGE}"
LIST=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$DST/tasks.txt")
qsymb_exec_ro bash /project/scripts/slurm/densify_runs.sh "/project/$DST" "/project/$LIST" "$STATES" "$BUDGET_S" "$MAX_GATES"
