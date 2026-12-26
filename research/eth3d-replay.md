# ETH3D reference replay

Use the [scope amendment](eth3d-protocol.md) and the pinned upstream evaluation tree in scratch. The three development scenes are courtyard, office and pipes. No benchmark images, poses, head weights or hidden features are in Git. The [inventory](eth3d-panel.json) includes the 13 original input sets. After the scope amendment all newly executed steps limit acquisition and inference to the named subset. Use of public data follows the [ETH3D license](https://www.eth3d.net/).

## From archived measurements

Python 3.11 and NumPy 1.26.4 suffice to check the policy and metrics hashes and reproduce the report. No GPU or data download is needed.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python3 -B -m omega_pilot.eth3d_analysis research/eth3d-28417
python3 -B -m unittest discover -s tests -p 'test_eth3d_reference.py' -v
```

For the original CPU replay, activate the pilot environment and supply the private source paths. The last argument is a new output directory. Copy policies.json beside the output to run the summary. Raw frame tensors never enter this step.

```bash
set -e
umask 077
source scripts/cluster-env.sh
module load python/3.11.5 cuda/12.9
source "$GEOMETRY_ROOT/venv/bin/activate"
upstream="$GEOMETRY_ROOT/upstream/vggt-omega-48b23c8ce72c9a8fcf987f0d7f43d8e4870759f6"
export PYTHONPATH="$upstream:${PYTHONPATH:-}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
root="$GEOMETRY_ROOT/datasets/eth3d-omega"
prepare="$GEOMETRY_ROOT/runs/eth3d-prepare-28415"
extract="$GEOMETRY_ROOT/runs/eth3d-extract-28417"
out=$(mktemp -d "$GEOMETRY_ROOT/runs/eth3d-analysis.XXXXXXXX")
python3 -B -m omega_pilot.eth3d_score "$root" "$prepare" "$extract" "$out/replay"
cp "$prepare/policies.json" "$out/replay/"
cp "$prepare/seal.json" "$out/replay/"
python3 -B -m omega_pilot.eth3d_analysis "$out/replay"
python3 -B -m omega_pilot.transfer_check "$GEOMETRY_ROOT/runs" "$out/replay"
```

## Regeneration only

Current scratch has the required inputs. New runs consume fair share and require the budget and checks in AGENTS.md. To reconstruct in a fresh scratch workspace use the pilot checkpoint, job 28370 features and committed development panel from 28405. The camera parser requires the cluster opencv/4.10.0 module. The supplementary torchvision 0.25.0+computecanada wheel was installed from the local wheelhouse in the private dataset folder, isolated from the pilot venv. Acquisition uses public HTTPS without a credential.

```bash
# Continue from the activated environment, skipping the replay above.
mkdir -p "$root"
pip install --no-index --no-deps --target "$root/extra" torchvision==0.25.0
( module load opencv/4.10.0
  python3 -B -m omega_pilot.eth3d_benchmark "$upstream" "$root" )
log="$GEOMETRY_ROOT/logs/eth3d-prepare-%j.log"
sbatch --test-only --account=def-jacobson --output="$log" scripts/eth3d-prepare.sbatch
sbatch --parsable --account=def-jacobson --output="$log" scripts/eth3d-prepare.sbatch
# Set first to the new successful CPU job ID. Verify its seal before submission.
test -s "$GEOMETRY_ROOT/runs/eth3d-prepare-${first:?}/seal.json"
log="$GEOMETRY_ROOT/logs/eth3d-extract-%j.log"
sbatch --test-only --account=def-jacobson --output="$log" scripts/eth3d-extract.sbatch "$first"
sbatch --parsable --account=def-jacobson --output="$log" scripts/eth3d-extract.sbatch "$first"
```

Use the new job IDs in the CPU replay. The initial preparation job staged all 13 sets. The new subset-only run should therefore have a different seal and the same frame assignments for the three selected scenes. The script reads only these three even if other inputs are present. The selected frame IDs are kept in their original order, including the nonchronological office sequence.
