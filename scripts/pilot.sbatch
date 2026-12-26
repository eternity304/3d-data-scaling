#!/bin/bash
#SBATCH --account=def-jacobson
#SBATCH --job-name=omega-pilot
#SBATCH --gres=gpu:b200:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=00:20:00

set -eo pipefail
export PILOT_PLAN="${1:-initial}"
umask 077
cd "$SLURM_SUBMIT_DIR"
source scripts/cluster-env.sh
module load python/3.11.5 cuda/12.9
source "$GEOMETRY_ROOT/venv/bin/activate"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$GEOMETRY_ROOT/upstream/vggt-omega-48b23c8ce72c9a8fcf987f0d7f43d8e4870759f6:${PYTHONPATH:-}"
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export PILOT_OUTPUT="$GEOMETRY_ROOT/runs/pilot-$SLURM_JOB_ID"
mkdir "$PILOT_OUTPUT"
git rev-parse HEAD > "$PILOT_OUTPUT/revision.txt"
git status --porcelain -- omega_pilot scripts/pilot.sbatch > "$PILOT_OUTPUT/status.txt"
test ! -s "$PILOT_OUTPUT/status.txt"
module -t list >  "$PILOT_OUTPUT/modules.txt" 2>&1
pip freeze --local > "$PILOT_OUTPUT/packages.txt"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
python -u -m omega_pilot.run
