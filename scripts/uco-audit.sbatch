#!/bin/bash
#SBATCH --account=def-jacobson
#SBATCH --job-name=omega-uco
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:05:00
#SBATCH --output=/scratch/%u/3d-data-scaling/logs/omega-uco-%j.log

set -eo pipefail
umask 077
cd "$SLURM_SUBMIT_DIR"
source scripts/cluster-env.sh
module load python/3.11.5 cuda/12.9 opencv/4.10.0
source "$GEOMETRY_ROOT/venv/bin/activate"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENCV_IO_ENABLE_OPENEXR=1
dest="$GEOMETRY_ROOT/runs/uco-$SLURM_JOB_ID"
mkdir "$dest"
git rev-parse HEAD > "$dest/revision.txt"
test "$(cat "$dest/revision.txt")" = "${1:?Pass the locked revision}"
test -z "$(git status --porcelain)"
module -t list > "$dest/modules.txt" 2>&1
python3 -B -u -m omega_pilot.uco_audit "$GEOMETRY_ROOT/datasets/uco3d-56f6662a" \
    "$GEOMETRY_ROOT/upstream/vggt-omega-48b23c8ce72c9a8fcf987f0d7f43d8e4870759f6" "$dest"
