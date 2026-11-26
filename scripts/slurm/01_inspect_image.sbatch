#!/bin/bash
#SBATCH --job-name=qsymb-inspect
#SBATCH --output=runs/slurm/%x_%j.out
#SBATCH --time=00:10:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --partition=caslake
#SBATCH --account=mpcs56430
#SBATCH --mail-type=BEGIN,END,FAIL
source scripts/slurm/env.sh
qsymb_exec_ro bash -c '
  echo "== /root"; ls -la /root
  echo "== rule files"; ls -la /root/rules_* /root/anchored_* 2>&1 | head -40
  echo "== jar"; ls -la /root/*.jar 2>&1
  echo "== tools"; for t in java egglog-experimental python3 mvn; do printf "%s: " $t; command -v $t || echo missing; done
  java -version 2>&1 | head -1; python3 --version
  python3 -c "import qiskit, sympy, z3; print(\"qiskit\", qiskit.__version__)"
  echo "== git"; git -C /root log -1 --oneline 2>&1 || true
  echo "== env"; echo "HOME=$HOME"; echo "PATH=$PATH"
  echo "== egglog binaries"; find /root /usr/local -maxdepth 5 -type f -name "egglog*" -perm -u+x 2>/dev/null
  echo "== egglog run"; echo "(check (= 1 1))" | egglog-experimental 2>&1 | tail -3
'
