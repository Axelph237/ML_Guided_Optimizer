#!/bin/bash
#SBATCH --job-name=qsymb-pull
#SBATCH --output=runs/slurm/%x_%j.out
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --partition=caslake
#SBATCH --account=mpcs56430
#SBATCH --mail-type=BEGIN,END,FAIL
source scripts/slurm/env.sh
mkdir -p "$IMAGE_DIR"
[ -f "$SIF" ] || "$APPTAINER" pull "$SIF" "$IMAGE_REF"
[ -f "$OVERLAY" ] || "$APPTAINER" overlay create --size 8192 "$OVERLAY"
ls -la "$IMAGE_DIR"
