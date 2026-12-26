#!/bin/bash
#SBATCH --account=def-lindell
#SBATCH --job-name=omega-balance
#SBATCH --partition=debug
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --time=00:10:00
#SBATCH --output=/scratch/%u/3d-data-scaling/logs/omega-balance-%j.log

set -eo pipefail
umask 077
test "${SLURM_CLUSTER_NAME:-}" = grillium || { echo "Requires Trillium GPU." >&2; exit 1; }
repo="${1:?Pass the absolute path to the project clone}"
source "$repo/scripts/cluster-env.sh"
cd "$GEOMETRY_ROOT"
dest="$GEOMETRY_ROOT/runs/balance-$SLURM_JOB_ID"
mkdir "$dest" "$dest/data" "$dest/tmp"
export TMPDIR="$dest/tmp" PYTHONDONTWRITEBYTECODE=1
export XDG_CACHE_HOME="$GEOMETRY_ROOT/cache" MPLCONFIGDIR="$dest/tmp"
export CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
git -C "$repo" rev-parse HEAD > "$dest/revision.txt"
test "$(cat "$dest/revision.txt")" = "${2:?Pass the revision tested before submission}"
git -C "$repo" status --porcelain > "$dest/status.txt"
test ! -s "$dest/status.txt"
module load StdEnv/2023 python/3.11.5 cuda/12.9
source "$GEOMETRY_ROOT/venv/bin/activate"
export PYTHONPATH="$repo:${PYTHONPATH:-}"
module -t list > "$dest/modules.txt" 2>&1
python3 -m pip freeze --local > "$dest/packages.txt"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
echo "Testing pairing, labels and hardware before training"
python3 -B -m unittest discover -s "$repo/tests" -p 'test_balance_data.py' -v
python3 -B -u -m omega_pilot.balance_train "$dest/data" "$dest"
