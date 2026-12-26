# Reproduce pilot 01

Run from the project clone in Bash. The existing private scratch root already contains the files below. Never replace an existing environment or run directory. The run uses the [FAIR Noncommercial Research License](https://github.com/facebookresearch/vggt-omega/blob/48b23c8ce72c9a8fcf987f0d7f43d8e4870759f6/LICENSE) release. No external data, view selection service or online logging is required.

## Inputs

- Official [source archive](https://codeload.github.com/facebookresearch/vggt-omega/tar.gz/48b23c8ce72c9a8fcf987f0d7f43d8e4870759f6) extracted under `$GEOMETRY_ROOT/upstream` without renaming its top-level directory. Observed archive SHA-256 is `7ee9d87cb0ab0efc42d9092332d3e0809ef379bafe2c7c293354378a5657793c`.
- Authorized [416 checkpoint](https://huggingface.co/facebook/VGGT-Omega/blob/1041e80fc0e911235d3426b0a3d9a81075111a53/vggt_omega_1b_416_reproduce.pt) under `$GEOMETRY_ROOT/checkpoints`. Use a credential-aware Hugging Face client if restoring this gated file. Verify its hash against the handoff before use.
- For a fresh environment load the modules below, then use `virtualenv --no-download "$GEOMETRY_ROOT/venv"` and install the recorded packages with `pip install --no-index -r research/pilot-packages.txt` inside that environment. These are cluster wheels. The script imports directly from the pinned upstream source tree.

## Run

```bash
source scripts/cluster-env.sh
module load python/3.11.5 cuda/12.9
source "$GEOMETRY_ROOT/venv/bin/activate"
export PYTHONPATH="$GEOMETRY_ROOT/upstream/vggt-omega-48b23c8ce72c9a8fcf987f0d7f43d8e4870759f6:${PYTHONPATH:-}"
python -B -m unittest discover -s tests -v
args=(--account=def-jacobson --output="$GEOMETRY_ROOT/logs/pilot-%j.log")
sbatch --test-only "${args[@]}" scripts/pilot.sbatch
# The next command consumes one B200 allocation. Run once for a new replication.
sbatch "${args[@]}" scripts/pilot.sbatch
```

The script requires clean tracked pilot code. Each job creates its own directory. Check Slurm state, the job log, Git revision and complete.json before analysis. The summary can be regenerated with `python -m omega_pilot.analyze "$GEOMETRY_ROOT/runs/pilot-$job"` using the returned job number in `job`. The analysis runs on CPU and requires only Python 3.11. Do not pool exact reruns as additional independent masks.

## Interpretation

The runner records the full per-scene pose matrices, intrinsics, depth and image hashes in manifest.json. Exact inputs are procedural. pre.json records all original metrics and the predictions made before fitting. arms.json records each arm's assignments, order, losses and per-query outcomes. These three files plus settings.json, repeat.json and complete.json are sufficient to run the analysis. The evaluation order within an arm is four scoring scenes followed by four development scenes. The primary result pools the repeated pairs by averaging error differences across orders before counting signs. The rank correlation between paired contrasts is descriptive and differs from LDS.
## Fresh-scene replication and offline audit

Append `replication` after `scripts/pilot.sbatch` in both Slurm commands to run the fresh-scene comparison. The replication uses one common cache, then restores the checkpoint between the two optimizers. The output directories are `pilot-$job/adamw` and `pilot-$job/sgd`. Wall times in complete.json run from the start of the shared process and are cumulative.

The [run records](runs) provide offline copies of the measured values. The JSON whitespace is compacted for storage. Compare any summary with the archived results via

```bash
python3 -B -m omega_pilot.analyze research/runs/28342-adamw
python3 -B -m omega_pilot.analyze research/runs/28347-adamw
python3 -B -m omega_pilot.analyze research/runs/28347-sgd
```

Each run has a revision.txt. For the exact first experiment use the runner at that revision. The joint analyzer was added later and understands both layouts. In scratch, pilot-28339 intentionally has no completion marker because exact replay failed. Do not analyze its predictions as a completed intervention.
