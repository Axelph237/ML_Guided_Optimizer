# Sourced by every sbatch script. Submit jobs from the project root.
set -euo pipefail

PROJECT_ROOT="${SLURM_SUBMIT_DIR:-$(pwd)}"
IMAGE_DIR="${IMAGE_DIR:-$PROJECT_ROOT/runs/image}"
SIF="$IMAGE_DIR/qsymb.sif"
OVERLAY="$IMAGE_DIR/qsymb-root.img"
IMAGE_REF="docker://xiaoqianghweye/qsymb:oopsla26-v2"
# Keep the pull cache next to the image instead of in the small home directory.
export APPTAINER_CACHEDIR="${APPTAINER_CACHEDIR:-$IMAGE_DIR/cache}"
# The image installs egglog-experimental under /root, which apptainer exec leaves off PATH.
export APPTAINERENV_PREPEND_PATH="/root/.cargo/bin:/root/egglog-experimental/target/release"

set +u; module load apptainer/1.4.1; set -u
APPTAINER="$(command -v apptainer)"

# The artifact hard-codes /root for its jar, rule files, and helper scripts.
# The overlay makes /root writable and persistent across jobs. Only one job
# may mount it read-write (rule synthesis); every other job mounts it :ro.
qsymb_exec_rw() {
  "$APPTAINER" exec --overlay "$OVERLAY" --pwd /root \
    --bind "$PROJECT_ROOT:/project" "$SIF" "$@"
}
qsymb_exec_ro() {
  "$APPTAINER" exec --overlay "$OVERLAY:ro" --writable-tmpfs --pwd /root \
    --bind "$PROJECT_ROOT:/project" "$SIF" "$@"
}
