#!/bin/bash
#SBATCH --job-name=qsymb-inspect
#SBATCH --output=runs/slurm/%x_%j.out
#SBATCH --time=00:15:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --partition=caslake
#SBATCH --account=mpcs56430
source scripts/slurm/env.sh
qsymb_exec_ro bash -c '
  echo "== /root"; ls -la /root
  echo "== rule files"; ls -la /root/rules_* /root/anchored_* 2>&1 | head -40
  echo "== jar"; ls -la /root/*.jar 2>&1
  echo "== tools"; for t in java egglog-experimental python3 mvn; do printf "%s: " $t; command -v $t || echo missing; done
  java -version 2>&1 | head -1; python3 --version
  python3 -c "import qiskit, sympy, z3; print(\"qiskit\", qiskit.__version__)"
  echo "== git"; git -C /root log -1 --oneline 2>&1 || true
'
