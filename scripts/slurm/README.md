# Slurm jobs for RCC

Submit every job from the project root, for example `sbatch scripts/slurm/00_pull_image.sbatch`. Logs go to `runs/slurm/<job-name>_<job-id>.out`, so create that folder once with `mkdir -p runs/slurm`.

Run the jobs in this order. Each one depends on the previous one finishing.

| Job | What it does | Requests |
|---|---|---|
| `00_pull_image.sbatch` | Pulls the Qsymb artifact image into `runs/image/qsymb.sif` and creates an 8 GB overlay that makes the image's `/root` writable | 4 CPUs, 16 GB, 1 h |
| `01_inspect_image.sbatch` | Lists what the image ships in `/root` (jar, rule files, tools). Read its log before running the next job | 1 CPU, 4 GB, 15 min |
| `02_kick_start.sbatch [gatesets...]` | Synthesizes the rule files into the overlay. Defaults to `ibmnew nam` | 16 CPUs, 64 GB, 24 h |
| `03_smoke_baseline.sbatch` | Milestone 1. Runs the unmodified optimizer on the 5 benchmarks in `smoke_benchmarks.txt` for 1 h each, in parallel, then compares the results with `paper_results/qsymb_ibmnew_results.csv` | 10 CPUs, 48 GB, 2 h |

## Partition and account

Every `.sbatch` file sets these two lines for UChicago RCC:

```
#SBATCH --partition=caslake
#SBATCH --account=mpcs56430
```

To change either one, edit those lines in each file. The time, CPU, and memory requests above are estimates and can be changed in the `#SBATCH` header of each file.

## Assumptions to check

- `env.sh` loads Apptainer with `module load apptainer`, falling back to `module load singularity`. If RCC names the module differently, change that line.
- The overlay can be mounted read-write by only one job at a time. Only `02_kick_start.sbatch` mounts it read-write. Every other job mounts it read-only.
