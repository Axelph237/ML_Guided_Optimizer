#!/bin/bash
#SBATCH --job-name=qsymb-eval
#SBATCH --output=runs/slurm/%x_%A_%a.out
#SBATCH --time=00:30:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --partition=caslake
#SBATCH --account=mpcs56430
#SBATCH --mail-type=END,FAIL
# One array task: one optimizer run of one circuit under one policy and seed.
# Submitted by 08_online_eval.sh, which sets --time from the run's timeout.
source scripts/slurm/env.sh
USAGE="usage: 08b_eval_task.sbatch <campaign dir> <timeout_s>"
CAMPAIGN="${1:?$USAGE}"
TIMEOUT_S="${2:?$USAGE}"
read -r POLICY GS SEED B < <(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$CAMPAIGN/tasks.txt")
# ranked-<label> is the ranked policy under another name; its runs go under that name.
RANKING_ENV=()
JAVA_POLICY="$POLICY"
case "$POLICY" in ranked*) JAVA_POLICY=ranked; RANKING_ENV=(QSYMB_RANKING="/project/$CAMPAIGN/ranking.json") ;; esac
qsymb_exec_ro env \
  QSYMB_JAR="/project/$CAMPAIGN/qsymb.jar" \
  QSYMB_BENCH_ROOT=/project/benchmarks \
  QSYMB_LOG_DIR="/project/$CAMPAIGN/logs/$POLICY/$GS/s$SEED" \
  QSYMB_SEED="$SEED" \
  QSYMB_POLICY="$JAVA_POLICY" \
  ${RANKING_ENV[@]+"${RANKING_ENV[@]}"} \
  bash /project/third_party/qsymb/optimize.sh -b "/project/$CAMPAIGN/lists/$B.txt" -t "$TIMEOUT_S" -g "$GS" -n 1 \
  -o "/project/$CAMPAIGN/out/$POLICY/$GS/s$SEED"
