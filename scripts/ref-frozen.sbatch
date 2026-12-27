#!/bin/bash
#SBATCH --account=def-jacobson
#SBATCH --job-name=ref-frozen
#SBATCH --cpus-per-task=2
#SBATCH --gres=gpu:b200:1
#SBATCH --mem=24G
#SBATCH --time=00:05:00
#SBATCH --output=/scratch/%u/3d-data-scaling/logs/ref-frozen-%j.log

set -eo pipefail
umask 077
cd "$SLURM_SUBMIT_DIR"
source scripts/cluster-env.sh
module load python/3.11.5 cuda/12.9
source "$GEOMETRY_ROOT/venv/bin/activate"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$GEOMETRY_ROOT/upstream/vggt-omega-48b23c8ce72c9a8fcf987f0d7f43d8e4870759f6:${PYTHONPATH:-}"
dest="$GEOMETRY_ROOT/runs/ref-frozen-$SLURM_JOB_ID"
mkdir "$dest"
git rev-parse HEAD > "$dest/revision.txt"
test "$(cat "$dest/revision.txt")" = "${1:?Pass the locked revision}"
test -z "$(git status --porcelain)"
module -t list > "$dest/modules.txt" 2>&1
python3 -B -u -m omega_pilot.reference_frozen "$GEOMETRY_ROOT/runs/ref-prepare-${2:?supply preparation job ID}" "$GEOMETRY_ROOT/checkpoints" "$dest" "${3:?supply panel digest}" "${@:4}"
