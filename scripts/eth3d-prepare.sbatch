#!/bin/bash
#SBATCH --account=def-jacobson
#SBATCH --job-name=omega-eth3d-prepare
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:04:00

set -eo pipefail
umask 077
cd "$SLURM_SUBMIT_DIR"
source scripts/cluster-env.sh
module load python/3.11.5 cuda/12.9
source "$GEOMETRY_ROOT/venv/bin/activate"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
upstream="$GEOMETRY_ROOT/upstream/vggt-omega-48b23c8ce72c9a8fcf987f0d7f43d8e4870759f6"
root="$GEOMETRY_ROOT/datasets/eth3d-omega"
export PYTHONPATH="$root/extra:$upstream:$upstream/eval:${PYTHONPATH:-}"
dest="$GEOMETRY_ROOT/runs/eth3d-prepare-$SLURM_JOB_ID"
mkdir "$dest"
git rev-parse HEAD > "$dest/revision.txt"
git status --porcelain -- omega_pilot scripts/eth3d-prepare.sbatch > "$dest/status.txt"
test ! -s "$dest/status.txt"
module -t list > "$dest/modules.txt" 2>&1
pip freeze --local > "$dest/packages.txt"
python -u -B -m omega_pilot.eth3d_prepare "$GEOMETRY_ROOT/runs" "$root" "$upstream" "$dest"
