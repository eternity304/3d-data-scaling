#!/bin/bash
#SBATCH --account=def-jacobson
#SBATCH --job-name=omega-grid
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=00:02:00
#SBATCH --output=/scratch/%u/3d-data-scaling/logs/omega-grid-%j.log

set -eo pipefail
umask 077
cd "$SLURM_SUBMIT_DIR"
source scripts/cluster-env.sh
module load python/3.11.5
source "$GEOMETRY_ROOT/venv/bin/activate"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
dest="$GEOMETRY_ROOT/runs/transfer-geometry-$SLURM_JOB_ID"
mkdir "$dest"
git rev-parse HEAD > "$dest/revision.txt"
test "$(cat "$dest/revision.txt")" = "${1:?Pass the locked revision}"
test -z "$(git status --porcelain)"
python3 -B -m omega_pilot.transfer_geometry "$dest/geometry.json"
