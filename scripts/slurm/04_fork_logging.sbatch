#!/bin/bash
#SBATCH --job-name=qsymb-forklog
#SBATCH --output=runs/slurm/%x_%j.out
#SBATCH --time=00:40:00
#SBATCH --cpus-per-task=10
#SBATCH --mem=64G
#SBATCH --partition=caslake
#SBATCH --account=mpcs56430
#SBATCH --mail-type=BEGIN,END,FAIL
# Milestone 2 live check: builds the learned-policy fork, then reruns the smoke
# benchmarks for 10 minutes each through the fork's optimize.sh with trajectory
# logging on. Validate the logs afterwards with scripts/validate_runs.py.
source scripts/slurm/env.sh
FORK=/project/third_party/qsymb
OUT="/project/runs/forklog_${SLURM_JOB_ID:-local}"
qsymb_exec_ro bash -c "cd $FORK/SymbolicOptimizer && mvn -q package -Dmaven.test.skip"
qsymb_exec_ro env \
  QSYMB_JAR="$FORK/SymbolicOptimizer/target/SymbolicOptimizer-1.0-SNAPSHOT-jar-with-dependencies.jar" \
  QSYMB_BENCH_ROOT="$FORK" \
  QSYMB_LOG_DIR="$OUT/logs" \
  bash "$FORK/optimize.sh" -b /project/scripts/slurm/smoke_benchmarks.txt -t 600 -g ibmnew -n 5 -o "$OUT"
# Informational only: 10 minutes is shorter than the paper's 1-hour budget.
qsymb_exec_ro python3 /project/scripts/compare_smoke.py "$OUT/summary.csv" "$FORK/paper_results/qsymb_ibmnew_results.csv" || true
