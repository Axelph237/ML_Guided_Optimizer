#!/bin/bash
#SBATCH --job-name=qsymb-smoke
#SBATCH --output=runs/slurm/%x_%j.out
#SBATCH --time=01:30:00
#SBATCH --cpus-per-task=10
#SBATCH --mem=64G
#SBATCH --partition=caslake
#SBATCH --account=mpcs56430
#SBATCH --mail-type=BEGIN,END,FAIL
# Milestone 1: runs the unmodified artifact on 5 small IBM-Eagle benchmarks
# with the paper's 1-hour budget, then compares against paper_results.
source scripts/slurm/env.sh
OUT="/project/runs/smoke_${SLURM_JOB_ID:-local}"
LIST="/project/scripts/slurm/smoke_benchmarks.txt"
qsymb_exec_ro bash -c "cd /root && bash optimize.sh -b $LIST -t 3600 -g ibmnew -n 5 -o $OUT"
qsymb_exec_ro python3 /project/scripts/compare_smoke.py \
  "$OUT/summary.csv" /project/third_party/qsymb/paper_results/qsymb_ibmnew_results.csv
