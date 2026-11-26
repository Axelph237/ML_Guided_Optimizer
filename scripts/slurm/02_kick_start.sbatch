#!/bin/bash
#SBATCH --job-name=qsymb-rules
#SBATCH --output=runs/slurm/%x_%j.out
#SBATCH --time=24:00:00
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --partition=caslake
#SBATCH --account=mpcs56430
# Synthesizes the concrete, symbolic, and anchored rule files into /root in the
# overlay. Usage: sbatch scripts/slurm/02_kick_start.sbatch ibmnew [nam ...]
source scripts/slurm/env.sh
if [ "$#" -eq 0 ]; then set -- ibmnew nam; fi
qsymb_exec_rw bash -c "cd /root && bash kick_start.sh $*"
qsymb_exec_ro bash -c 'wc -l /root/rules_*_q3_*.txt /root/anchored_*_q3*.txt'
