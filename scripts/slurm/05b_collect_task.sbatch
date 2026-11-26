#!/bin/bash
#SBATCH --job-name=qsymb-collect
#SBATCH --output=runs/slurm/%x_%A_%a.out
#SBATCH --time=00:30:00
#SBATCH --cpus-per-task=10
#SBATCH --mem=64G
#SBATCH --partition=caslake
#SBATCH --account=mpcs56430
#SBATCH --mail-type=END,FAIL
# One array task: runs up to 5 training circuits in parallel with trajectory
# logging, for one gate set and one seed. Submitted by 05_collect.sh.
source scripts/slurm/env.sh
CAMPAIGN="${1:?usage: 05b_collect_task.sbatch <campaign dir> <timeout_s>}"
TIMEOUT_S="${2:?usage: 05b_collect_task.sbatch <campaign dir> <timeout_s>}"
read -r GS SEED K LIST < <(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$CAMPAIGN/tasks.txt")
qsymb_exec_ro env \
  QSYMB_JAR="/project/$CAMPAIGN/qsymb.jar" \
  QSYMB_BENCH_ROOT=/project/benchmarks \
  QSYMB_LOG_DIR="/project/$CAMPAIGN/logs/$GS/s$SEED" \
  QSYMB_SEED="$SEED" \
  bash /project/third_party/qsymb/optimize.sh -b "/project/$LIST" -t "$TIMEOUT_S" -g "$GS" -n 5 \
  -o "/project/$CAMPAIGN/out/$GS/s$SEED/task$K"
