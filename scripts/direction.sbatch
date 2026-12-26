#!/bin/bash
#SBATCH --account=def-jacobson
#SBATCH --job-name=omega-direction
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:01:30

set -eo pipefail
umask 077
cd "$SLURM_SUBMIT_DIR"
source scripts/cluster-env.sh
module load python/3.11.5 cuda/12.9
source "$GEOMETRY_ROOT/venv/bin/activate"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$GEOMETRY_ROOT/upstream/vggt-omega-48b23c8ce72c9a8fcf987f0d7f43d8e4870759f6:${PYTHONPATH:-}"
dest="$GEOMETRY_ROOT/runs/direction-$SLURM_JOB_ID"
mkdir "$dest"
git rev-parse HEAD > "$dest/revision.txt"
git status --porcelain -- omega_pilot scripts/direction.sbatch > "$dest/status.txt"
test ! -s "$dest/status.txt"
module -t list > "$dest/modules.txt" 2>&1
pip freeze --local > "$dest/packages.txt"
python -u -B -m omega_pilot.direction_run "$GEOMETRY_ROOT" "$GEOMETRY_ROOT/runs/dose-${1:?supply the dose job ID}/replay" "$dest/replay"
