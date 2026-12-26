#!/bin/bash
#SBATCH --account=def-jacobson
#SBATCH --job-name=omega-tda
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
export PYTHONPATH="$GEOMETRY_ROOT/upstream/vggt-omega-48b23c8ce72c9a8fcf987f0d7f43d8e4870759f6:${PYTHONPATH:-}"
dest="$GEOMETRY_ROOT/runs/tda-$SLURM_JOB_ID"
mkdir "$dest"
git rev-parse HEAD > "$dest/revision.txt"
git status --porcelain -- omega_pilot scripts/tda.sbatch > "$dest/status.txt"
test ! -s "$dest/status.txt"
module -t list > "$dest/modules.txt" 2>&1
pip freeze --local > "$dest/packages.txt"
cache="$GEOMETRY_ROOT/runs/regimes-28370"
if [[ $# == 0 ]]; then
    python -u -B -m omega_pilot.tda_run "$cache" "$dest/replay"
elif [[ $# == 1 && $1 =~ ^[0-9]+$ ]]; then
    python -u -B -m omega_pilot.tda_repeat "$cache" "$GEOMETRY_ROOT/runs/tda-$1/replay" "$dest/replay"
else
    echo "Expected no arguments or a reference job ID" >&2
    exit 2
fi
