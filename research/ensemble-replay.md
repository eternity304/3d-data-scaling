# Reproduce the order-averaged attribution comparison

26 December 2026 · [Decision](ensemble-results.md) · [Protocol](ensemble-protocol.md) · [Run archive](ensemble-28398)

## Check from archived measurements

Use Python 3.11 with NumPy 1.26.4 from the repository root. The report checks the frozen file digests, rebuilds the split, schedules and exclusion bank, recalculates the top removals and checks the number of unique replays. No model, credentials or training are needed.

```bash
set -e
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
dest=$(mktemp -d)
out=research/ensemble-28398
python3 -B -m omega_pilot.ensemble_analysis "$out" research/tda > "$dest/summary.json"
python3 -B -m omega_pilot.ensemble_audit "$out" research/tda > "$dest/audit.json"
python3 -B -m omega_pilot.ensemble_figure "$dest/summary.json" > "$dest/curve.svg"
python3 -B -m omega_pilot.ensemble_geometry "$out" research/tda > "$dest/geometry.json"
for f in summary.json audit.json curve.svg geometry.json; do cmp "$out/$f" "$dest/$f"; done
python3 -B -m unittest discover -s tests -p 'test_ensemble*.py' -v
```

Small numerical differences can occur across BLAS implementations. The tests also recompute all group means using an independent ordinal-rank formula and verify overlap directly from archived scores.

## Artifact mapping

- [Design](ensemble-28398/design.json) records the input IDs within job 28370, 32 permutations, 100 fresh masks, source seeds and optimizer rate. The [prior triples](tda/original/top.json) and existing 100 random masks were excluded from the new random bank.
- scores.npz contains trajectory and cosine arrays in scoring seed order, 16 × 256 × 50. [Top IDs](ensemble-28398/top.json), [numerical checks](ensemble-28398/checks.json), scores and design were [sealed](ensemble-28398/frozen.json) before evaluating any deletions.
- outcomes.npz contains the evaluation seed IDs, intact losses (16 × 50), random deletion changes (16 × 100 × 50) and query-specific deletion changes for each method (16 × 50). The suffixes a and b identify disjoint scoring halves. The wrong suffix indicates a cyclic one-query shift. All changes subtract the intact loss on the same order. No model weights, images or hidden features are included.
- The full analysis uses [paired uncertainty](../omega_pilot/ensemble_stats.py), [report generation](../omega_pilot/ensemble_analysis.py) and [selection checks](../omega_pilot/ensemble_audit.py). Read the [reference setup](tda-protocol.md) for the checkpoint, training loss and data split.

## Slurm record and numerical checks

The design was locked at b1b04d8. The [CPU script](../scripts/ensemble.sbatch) used cached inputs under runs/regimes-28370, the existing private environment, one CPU, 4 GiB, a five-minute cap and def-jacobson. Both requests passed --test-only. No GPU was allocated.

| Job | Git revision | Elapsed | Outcome |
| --- | --- | ---: | --- |
| 28396 | 1409d38 | 34 s | Stopped in scoring. No evaluation data produced. |
| 28398 | 951c1e5 | 92 s | Completed all 16 scoring and 16 evaluation schedules. |

In the first run one of 150 central differences on order 6107 missed the numerical tolerance. The maximum discrepancy at step 10⁻⁴ was 1.970 × 10⁻¹⁰. The retry evaluated this schedule first. At steps 10⁻⁵ and 2.5 × 10⁻⁶ the discrepancies were 1.934 × 10⁻¹² and 5.691 × 10⁻¹². All three steps are now logged. The original tolerances apply to the finest step. Across scoring orders the maximum fine-step discrepancy was 8.50 × 10⁻¹² and the maximum weight difference versus PyTorch AdamW was 6.94 × 10⁻¹⁸. Neither the analytical score nor the schedules changed.

[Job 28398](ensemble-28398/complete.json) used 248 unique deletion sets per evaluation order (3,968 filtered fits plus 16 intact fits). Repeated targeted sets share a replay. Archived [revision](ensemble-28398/revision.txt), [modules](ensemble-28398/modules.txt) and [packages](ensemble-28398/packages.txt) reproduce the execution environment. Private scratch runs/ensemble-28398/replay is the original output. Total Slurm usage including the failure was 126 CPU-seconds at billing 1521, or 191,646 weighted seconds before decay. The queue was empty after the run.
