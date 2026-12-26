# Perfect recovery on 16 clips vanishes with new surface textures

26 December 2026. All four configurations passed the [locked memorization test](fit-protocol.md) in both seeds. Even the original width-64 joint model recovered every training camera pair by the 500-update check. On fixed geometry with new textures, the best individual run recovered one pair out of 48. On 16 fresh layouts every run did worse than a stationary camera in mean rotation error.

![Paired training and transfer counts](fit-1656254/fit.svg)

## Evidence

Each cell with two counts lists seeds 83001 and 83002 in that order. Joint success requires rotation within 2° and translation direction within 15°. All runs started at 0/48 and achieved 48/48 at updates 500, 900 and 1,000, including 24/24 opposing and 24/24 reinforcing pairs. The table reports mean new-layout rotation error across seeds.

| Width and loss | Training at 100 /48 | New textures /48 | New layouts /384 | New layout error |
|---|---:|---:|---:|---:|
| 64 joint | 13, 13 | 0, 1 | 1, 1 | 9.50° |
| 64 camera | 27, 32 | 0, 0 | 1, 1 | 10.03° |
| 128 joint | 32, 26 | 0, 0 | 1, 1 | 9.22° |
| 128 camera | 48, 48 | 0, 0 | 0, 1 | 9.78° |

The stationary camera has 7.754° error on every bank. At the final training check, mean errors ranged from 0.0002° to 0.0246°. A cyclic support permutation against unchanged labels gave 0/48 everywhere and about 12.46° error. Disabling cross-view attention at inference reduced joint recovery to 0–13/48. These controls show sensitivity to support assignment and attention. Both can also disrupt memorized predictions.

On new layouts the individual runs correctly recovered rotation for 6–18 pairs and direction for 13–21 out of 384. Predicted turn magnitudes averaged 5.71°–7.03° per run, so large errors coexist with substantial motion output. This differs from the near-stationary predictions in the [balance pilot](balance-results.md), which used different motions, batches and exposure counts. See the [per-seed measurements](fit-1656254/report.json).

## Exploratory reversal check

After seeing the transfer failure we compared pairs of clips that reverse world turn at fixed travel or reverse travel at fixed world turn. For each corresponding support, project the change in the predicted rotation matrix or translation vector onto the corresponding true change, then divide by its squared norm. A gain of one matches the target component, zero indicates no response along it, and a negative value reverses it. Ordering counts positive gains with half credit for ties.

Training ordering was perfect. On new layouts, mean gains ranged from −0.011 to 0.069 for turn and −0.116 to 0.054 for travel. Correct ordering varied from 47.9% to 58.3% for turn and 42.7% to 58.3% for travel. Thus the joint thresholds alone do not explain the failure. These [additional diagnostics](fit-1656254/response.json) reuse the same layouts and are descriptive. Supports, seeds and variants share inputs and cannot be pooled as independent trials.

## Decision

Width 64 (417,352 parameters) and the current joint objective suffice for fitting these examples. Width 128 (1,621,128 parameters) and removing auxiliary losses both accelerated early fitting here. Neither intervention rescued transfer. Two training scenes confound layout with motion axis. A single texture replacement per layout demonstrates dependence on appearance in these examples but cannot identify the underlying feature or establish a general capacity limit. This is the small synthetic proxy. The [original VGGT-Ω measurements](reversal-results.md) used different inputs and resolution.

Keep width 64 and the joint loss. Next test whether **texture diversity during training** improves fixed-geometry transfer. Pair one versus multiple surface realizations per layout at equal updates, with both axes on every layout in both arms. Share initializations, motion schedules and geometry. Reserve fresh texture and layout seeds. Measure matched reversal gain and angular error against stationary before any camera attribution or broader scaling. Use the present banks only for development.

## Provenance and offline replay

Trillium job 1656254 ran on one debug H100 under def-lindell at revision bcccf0b4ddb16dbe818bd76be9eb30697ad2f039. Slurm recorded 137 seconds (0.0381 GPU-hours), billing 1, exit 0. No retries. Verified three banks, labels, eight prediction archives and all eight final model and AdamW state files against [the manifest](fit-1656254/training.json). Trillium scratch holds originals at /scratch/harryscz/3d-data-scaling/runs/fit-1656254 and the job log under logs/omega-fit-1656254.log. The compact archive includes every pose needed below. With the scratch environment active, run from the clone.

```bash
source scripts/cluster-env.sh
folder=research/fit-1656254
python3 -B -m omega_pilot.fit_report "$folder"
python3 -B -m omega_pilot.fit_response "$folder"
python3 -B -m omega_pilot.fit_plot "$folder/report.json" > "$GEOMETRY_ROOT/fit-replay.svg"
python3 -B -m unittest discover -s tests -p 'test_fit*.py' -v
```
