# Reproduce the attribution comparison

26 December 2026 · [Results](benchmark-results.md) · [Protocol](benchmark-protocol.md)

## Offline checks

The analysis uses NumPy 1.26.4, Python 3.11 and files in Git. Use the repository root. No allocation, download or credentials are required.

```bash
set -e
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python3 -B -m unittest discover -s tests -p test_benchmark_archive.py -v
python3 -B -m omega_pilot.benchmark_analysis research > /tmp/omega-benchmark-$$.json
```

Compare against [the summary](benchmark-summary.json), allowing floating-point roundoff across libraries. [Job 28398](ensemble-28398) contains the design, random removal outcomes, cosine and trajectory scores. [Job 28401](benchmark-28401) and [job 28403](benchmark-28403) contain manifests and scoring diagnostics. Before archiving, the analysis checks frozen digests of the raw scores, reconstructs means and halves and computes bootstrap inputs from each raw score panel. The archived panels contain one prediction sum per order, deletion and query. The full scoring tensors remain in private scratch. Process peak memory and replay counts are in each complete.json. The first job's sums.npz contained the exact Hessian predictions only. The analysis derives panels.npz uniformly from scores.npz across jobs.

The scoring labels map to the methods in [the protocol](benchmark-protocol.md). The keys hvp and hvp10 denote damped exact-Hessian CG. The key astra denotes Wang et al. The schedule bootstrap resamples the same indices across all methods. QLD is in raw squared chord units in JSON.

## Regeneration

Reuse the [job 28370 inputs](regime-replay.md) and [job 28398 design](ensemble-replay.md). Verify the environment, Git revision and Slurm budget first. Training and model scoring belong on compute nodes. The following illustrates the two stages with the current script. These jobs have already run.

```bash
source scripts/cluster-env.sh
log="$GEOMETRY_ROOT/logs/benchmark-%j.log"
sbatch --test-only --account=def-jacobson --output="$log" scripts/benchmark.sbatch
sbatch --parsable --account=def-jacobson --output="$log" scripts/benchmark.sbatch
# Set first to the completed job ID before the ASTRA-only pass.
sbatch --test-only --account=def-jacobson --output="$log" --time=00:02:00 scripts/benchmark.sbatch "${first:?}"
sbatch --parsable --account=def-jacobson --output="$log" --time=00:02:00 scripts/benchmark.sbatch "$first"
```

For original artifact reconstruction, copy research/tda and research/ensemble-28398 into an empty temporary research directory. Pass that directory as the first argument to omega_pilot.benchmark_analysis with --archive-from "$GEOMETRY_ROOT/runs". The analysis expects the two original job directory names. For new job IDs, use a separate staging directory with those names pointing to the new runs and keep the actual IDs in the provenance. The archiver refuses existing output directories.

## Accounting

Both jobs used def-jacobson, one CPU, 4 GiB, zero GPUs and billing 1521. The private paths relative to scratch 3d-data-scaling are runs/benchmark-28401 and runs/benchmark-28403. The jobs used revisions f58b282 and 5fbeb9d respectively. Slurm elapsed 37 and 16 seconds, totaling 80,613 weighted seconds before decay. Job-wide Python peak RSS was 682,352 and 685,064 KiB. Across 16 scorers the recorded scoring blocks took 0.064 s for cosine, 0.130 s for projected TRAK, 0.960 s for diagonal SOURCE accumulation, 2.727 s for EK-FAC, 2.901 s for exact Hessian CG, 2.504 s for GGN CG and 7.205 s for ASTRA including its rate estimate. The times exclude shared inputs such as checkpoint gradients and curvature blocks. See both checks.json files for the detailed breakdown. Trajectory scores came from the earlier job. Timings across different jobs and shared computations cannot establish an end-to-end speed ranking.
