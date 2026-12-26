# Training texture diversity improves a narrow transfer test

26 December 2026. Ten textures per layout improved joint camera recovery in all four paired runs on fresh surfaces of known layouts. Success rose from **0.23% to 0.81%**. On new layouts it went from **0.36% to 0.52%**, with one reversal across seeds. Every run had higher mean rotation error than a stationary camera. **Neither panel passed the [locked decision rule](texture-protocol.md).**

![Camera recovery by training policy and seed](texture-1656703/texture.svg)

## Paired comparisons

Counts are successful support poses out of 768 per seed per panel. A pose must have at most 2° rotation error and 15° translation-direction error. Each policy used 1,000 updates with matched layout and motion order. Only the training surface schedule differed.

| Seed | Fresh, one | Fresh, ten | Change | Novel, one | Novel, ten | Change |
|---|---:|---:|---:|---:|---:|---:|
| 85001 | 3 | 5 | +2 | 1 | 4 | +3 |
| 85002 | 2 | 7 | +5 | 2 | 8 | +6 |
| 85003 | 1 | 6 | +5 | 5 | 0 | −5 |
| 85004 | 1 | 7 | +6 | 3 | 4 | +1 |

The mean gain was 0.586 percentage points on fresh surfaces and 0.163 points on novel layouts. Each row uses the same evaluation scenes. Multiple views, textures and seeds share data. These are descriptive results from four training layouts and sixteen new layouts.

| Mean over seeds | Fresh, one | Fresh, ten | Novel, one | Novel, ten |
|---|---:|---:|---:|---:|
| Rotation pass | 3.09% | 3.71% | 3.16% | 2.96% |
| Translation direction pass | 5.57% | 7.19% | 5.18% | 5.99% |
| Rotation error | 9.654° | 8.261° | 9.514° | 8.218° |
| Error with shuffled supports | 9.615° | 8.667° | 9.603° | 8.501° |
| Predicted turn | 6.258° | 4.078° | 6.122° | 3.646° |
| World turn reversal gain | 0.0005 | 0.0408 | 0.0130 | 0.0277 |
| Travel reversal gain | 0.0061 | 0.0658 | −0.0302 | 0.0259 |

The stationary reference is 7.754° on both panels. All ten-texture runs beat their shuffled controls and had positive mean responses to both reversals. The [reversal projection](fit-results.md) equals one for a perfect response. The measured responses were small. On novel layouts, mean rotation error fell while the proportion meeting the 2° threshold also fell. Neither comparison supports launching camera attribution.

## How much of the change depends on the correct turn sign?

After the locked comparison we rescored each prediction against the opposite world turn at unchanged magnitude. Average the actual and reversed angular errors to obtain an error independent of the target sign. Subtract actual error from this average to measure the advantage of the correct sign. This gives an exact decomposition of the error difference, without fitting another model.

On novel layouts, the 1.296° reduction breaks down into **1.211° lower sign-averaged error** and **0.085° larger correct-sign advantage**. On fresh surfaces the corresponding contributions were 1.141° and 0.252°. Thus most of the improvement survives removal of target sign information. The smaller predicted turns are consistent with this finding. The decomposition cannot separate changes in magnitude from changes in axis alignment.

## Interpretation and next decision

On the 192 training pairs shared within each seed, one texture yielded 157–159 successes and ten yielded 3–22. Each common clip had 250 exposures versus 25. This comparison answers a fixed-budget sampling question. Learning speed and exposure frequency remain alternative explanations for the weak transfer. The two-layout [memorization check](fit-results.md) used more repeats per clip and only one axis per layout. Avoid a direct causal comparison across jobs. All runs here used the small synthetic proxy, with no original VGGT-Ω weights or final test data.

Before more training, use the eight saved states for a frozen [patch correspondence check](retrieval-results.md) on the same motion grids. Compare final-token retrieval for visible displaced patches with initialization, patch projection and mismatched textures. This will test whether training with varied textures preserves correspondences that the camera readout fails to use. Keep TDA and scaling on hold.

## Reproduction

Trillium job 1656703 at ec552736bf7da89a535ae394eef79815340a4c50 used one debug H100 under def-lindell for 143 seconds including setup (0.0397 GPU-hours, billing 1, exit 0, no retries). Trillium scratch contains the originals in /scratch/harryscz/3d-data-scaling/runs/texture-1656703 with the job log under logs/omega-texture-1656703.log. Verified the hashes of all three banks, labels, orders, eight sets of predictions and eight final checkpoints against the [training record](texture-1656703/training.json). The [full report](texture-1656703/report.json) includes both components, motion regimes, controls, trajectories on common inputs and reversal diagnostics.

From the repository with the scratch environment active, replay the compact archive without allocating a GPU.

```bash
source scripts/cluster-env.sh
folder=research/texture-1656703
python3 -B -m omega_pilot.texture_report "$folder"
python3 -B -m omega_pilot.texture_plot "$folder/report.json" > "$GEOMETRY_ROOT/texture-replay.svg"
python3 -B -m unittest discover -s tests -p 'test_texture*.py' -v
```
