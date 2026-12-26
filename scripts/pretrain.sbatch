#!/bin/bash
#SBATCH --account=def-jacobson
#SBATCH --job-name=omega-pretrain
#SBATCH --gpus=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=00:04:00

set -eo pipefail
# Template only. Verify the target partition and environment on Trillium before submission.
case "${SLURM_CLUSTER_NAME:-}" in
    trillium|trillium-*|trillium_*) ;;
    *) echo "From-scratch pretraining is restricted to Trillium." >&2; exit 1 ;;
esac
umask 077
cd "$SLURM_SUBMIT_DIR"
source scripts/cluster-env.sh
module load python/3.11.5 cuda/12.9
source "$GEOMETRY_ROOT/venv/bin/activate"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
dest="$GEOMETRY_ROOT/runs/pretrain-$SLURM_JOB_ID"
mkdir "$dest"
git rev-parse HEAD > "$dest/revision.txt"
git status --porcelain -- omega_pilot scripts/pretrain.sbatch > "$dest/status.txt"
test ! -s "$dest/status.txt"
module -t list > "$dest/modules.txt" 2>&1
pip freeze --local > "$dest/packages.txt"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
python -u -B -m omega_pilot.pretrain "$GEOMETRY_ROOT/runs/pretrain-data-${1:?data job ID}" "$dest"
