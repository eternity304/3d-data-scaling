#!/bin/bash
#SBATCH --account=def-jacobson
#SBATCH --job-name=factor-frozen
#SBATCH --cpus-per-task=2
#SBATCH --gres=gpu:b200:1
#SBATCH --mem=24G
#SBATCH --time=00:03:00

set -eo pipefail
umask 077
cd "$SLURM_SUBMIT_DIR"
source scripts/cluster-env.sh
module load python/3.11.5 cuda/12.9
source "$GEOMETRY_ROOT/venv/bin/activate"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$GEOMETRY_ROOT/upstream/vggt-omega-48b23c8ce72c9a8fcf987f0d7f43d8e4870759f6:${PYTHONPATH:-}"
dest="$GEOMETRY_ROOT/runs/factor-frozen-$SLURM_JOB_ID"
mkdir "$dest"
git rev-parse HEAD > "$dest/revision.txt"
git status --porcelain -- omega_pilot scripts/factor-frozen.sbatch > "$dest/status.txt"
test ! -s "$dest/status.txt"
module -t list > "$dest/modules.txt" 2>&1
pip freeze --local > "$dest/packages.txt"
source_dir="$GEOMETRY_ROOT/runs/factor-prepare-${1:?supply the preparation job ID}"
python -u -B -m omega_pilot.factor_frozen "$source_dir" \
    "$GEOMETRY_ROOT/checkpoints/vggt_omega_1b_416_reproduce.pt" "$dest"
