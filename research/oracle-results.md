# What accurate patch labels leave unresolved

26 December 2026. On 768 synthetic pairs with translation and rotation, both calibrated solvers recovered every pose from exact visible correspondences. Replacing each target by the representative pixel of its **correct** 8 × 8 patch left 140 successful poses with known anchor depth and 44 without. Correct patch selection alone gave unreliable camera recovery in this setup.

![Pose success by grid and solver, with alignment sensitivity](oracle-precision.svg)

## Locked comparison

The [protocol](oracle-protocol.md) fixes 32 fresh layouts, 640 four-view clips at 64 × 64 and 1,920 pairs. The primary subset uses nonzero turns and nominal baselines 0.16 and 0.72. The median pair has 52 visible queries. The same queries and intrinsics go to both solvers. PnP receives true 3D anchor points. The essential matrix solver receives only calibrated 2D matches at pose estimation. Both use ground-truth visibility.

Success requires ≤2° rotation error and ≤15° signed translation-direction error. Failed solves and undefined moving directions count against success. Depth accuracy averages the fraction of points per pair with positive depths and under 10% relative error after two-view triangulation. Only this scoring step supplies true translation length to set scale. Failed estimates contribute zero.

| Target precision | Pose with depth | Pose without depth | Triangulated depth accuracy |
|---|---:|---:|---:|
| Continuous | 100% | 100% | 100% |
| 1 pixel | 99.87% | 34.64% | 13.33% |
| 2 pixels | 88.15% | 22.66% | 11.66% |
| 4 pixels | 46.09% | 6.38% | 9.36% |
| 8 pixels | 18.23% | 5.73% | 5.96% |

From exact to 8 pixels, success fell **81.77 percentage points** with depth (95% interval 79.30–84.38) and **94.27 points** without (93.36–95.31). Intervals use 5,000 paired resamples of whole layouts stratified by travel axis. They describe variation within this renderer and motion design.

At 8 pixels, PnP returned all poses but 138 translations were effectively zero. Median rotation error was 2.45° over solved poses and median direction error was 8.61° over defined directions. The essential matrix procedure rejected 180 pairs. Corresponding medians were 4.57° and 10.38°. Restricting direction summaries to defined estimates hides important failures.

Baseline mattered. At 8 pixels the narrower primary baseline gave 4.95% and 0.26% pose success with and without depth, versus 31.51% and 11.20% for the wider baseline. The separate 0.025 low-parallax panel gave 2.08% and 0.26%. For zero travel we scored rotation alone and gave the ray solver knowledge of the motion regime. See [all strata](oracle-28524/summary.json).

## Why the grid origin matters

The original 4-pixel grid moves a stationary sample from offset 4.5 to 6.5 in both axes. The stationary control consequently passed only 46.88% with depth and 6.25% without. We retained those results and ran an [exploratory check](oracle-grid-28528/summary.json) rounding displacements relative to each anchor. Stationary success returned to 100% at every precision.

| Alternative rounding | Mixed motion with depth | Mixed motion without depth |
|---|---:|---:|
| Relative, 1 pixel | 99.87% | 34.64% |
| Relative, 2 pixels | 91.41% | 17.58% |
| Relative, 4 pixels | 63.67% | 9.77% |
| Relative, 8 pixels | 22.40% | 5.73% |
| Geometric centers at both ends, 8 pixels | 18.62% | 5.73% |

Relative rounding can change the target cell. The geometric-center check keeps cell identity and shifts both representatives by half a pixel per axis at fixed anchor depth. The 8-pixel conclusion holds under these choices. Intermediate rates depend on alignment.

## Does the pilot also miss the correct patch?

We separately fit the same robust PnP estimator to every source of target labels using identical visible queries and true anchor depth. This changes the estimator from the first table. Top-one accuracy averages within pairs first.

| Source of target patch | Correct patch | Pose success |
|---|---:|---:|
| Oracle | 100% | 118/768 (15.36%) |
| RGB cosine | 33.55% | 40/768 (5.21%) |
| Frozen 2,000-scene pilot, seed 74001 | 13.09% | 6/768 (0.78%) |
| Frozen 2,000-scene pilot, seed 74002 | 12.38% | 3/768 (0.39%) |

Both wrong patch selection and imprecise localization within a correct patch warrant investigation. This controlled readout cannot establish why the learned camera head failed. A model can use distributed features across four views. The two-view solver also depends on conditioning and its grid-dependent RANSAC tolerance.

## Decision and replay

Compare frozen [VGGT-Ω retrieval and direct camera predictions](omega-diagnostic.md) on intact and texture-swapped inputs. If cameras work despite poor top-one retrieval, examine other ways to read out geometry before making retrieval a training target. In a follow-up, test within-patch offsets against the same solvers, with a fixed tolerance sensitivity check. Hold camera attribution and scaling.

The [locked measurements](oracle-28524/oracle.npz) and [alignment measurements](oracle-grid-28528/grid.npz) include pair-level arrays. Each directory records the design, hashes, revision and environment. Jobs 28524 and 28528 used commits a1d2641 and a7fc52a respectively. From the repo root with NumPy installed, reproduce both JSON summaries and the figure offline.

```bash
python3 -B -m omega_pilot.oracle_report research/oracle-28524
python3 -B -m omega_pilot.oracle_report research/oracle-grid-28528
python3 -B -m omega_pilot.oracle_plot research/oracle-28524/summary.json research/oracle-grid-28528/summary.json > /tmp/oracle-precision.svg
```
