#!/bin/bash
#SBATCH --account=def-lindell
#SBATCH --job-name=omega-pretrain
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --partition=debug
#SBATCH --output=/scratch/%u/3d-data-scaling/logs/omega-pretrain-%j.log
#SBATCH --time=00:04:00

set -eo pipefail
# Historical experiment. Submit from the project root on the Trillium GPU login host.
case "${SLURM_CLUSTER_NAME:-}" in
    grillium|trillium|trillium-*|trillium_*) ;;
    *) echo "From-scratch pretraining is restricted to Trillium." >&2; exit 1 ;;
esac
umask 077
cd "$SLURM_SUBMIT_DIR"
source scripts/cluster-env.sh
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
cd "$GEOMETRY_ROOT"
module load StdEnv/2023 python/3.11.5 cuda/12.9
source "$GEOMETRY_ROOT/venv/bin/activate"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
dest="$GEOMETRY_ROOT/runs/pretrain-$SLURM_JOB_ID"
mkdir "$dest"
git -C "$SLURM_SUBMIT_DIR" rev-parse HEAD > "$dest/revision.txt"
git -C "$SLURM_SUBMIT_DIR" status --porcelain -- omega_pilot scripts/pretrain.sbatch > "$dest/status.txt"
test ! -s "$dest/status.txt"
module -t list > "$dest/modules.txt" 2>&1
pip freeze --local > "$dest/packages.txt"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
python -u -B -m omega_pilot.pretrain "$GEOMETRY_ROOT/runs/pretrain-data-${1:?data job ID}" "$dest"
