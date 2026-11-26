#!/bin/bash
#SBATCH --job-name=qsymb-build
#SBATCH --output=runs/slurm/%x_%j.out
#SBATCH --time=00:15:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --partition=caslake
#SBATCH --account=mpcs56430
#SBATCH --mail-type=FAIL
# Builds the fork once and copies the jar into the campaign folder, so a later
# rebuild cannot change the code a running campaign uses.
source scripts/slurm/env.sh
CAMPAIGN="${1:?usage: 05a_build_jar.sbatch <campaign dir>}"
FORK=/project/third_party/qsymb/SymbolicOptimizer
qsymb_exec_ro bash -c "cd $FORK && mvn -q package -Dmaven.test.skip && cp target/SymbolicOptimizer-1.0-SNAPSHOT-jar-with-dependencies.jar /project/$CAMPAIGN/qsymb.jar"
ls -la "$CAMPAIGN/qsymb.jar"
