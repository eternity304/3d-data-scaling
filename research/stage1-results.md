# Stage 1 • Point accuracy masks a failure to recover camera motion

26 December 2026. **Keep camera attribution on hold.** Both 2000-scene models missed the [prespecified criteria](stage1-protocol.md) on 32 new layouts. The camera estimates were close to zero and the direction of small residuals was unreliable. Additional data helped predict depth in this simulator. A gain in joint point error would be ambiguous evidence for selecting training views that teach camera geometry.

![Training trajectories, paired scene evaluation](stage1-28470/curves.svg)

## Paired motion tests

Each layout contributed 32 four-view clips, with the same anchor across motion changes. For each sign reversal keep the other motion component, magnitudes, texture, intrinsics and scene fixed. Correct ordering means the model gives the positive path a larger signed estimate than the negative path. Ties get half credit. The stationary rotation error on this panel is 4.8128°. Brackets show 95% paired bootstrap intervals over layouts, stratified by axis. No pooling of individual frames as independent samples.

| Training scenes | Seed | Travel ordered correctly | Turn ordered correctly | Rotation error |
| ---: | ---: | ---: | ---: | ---: |
| 200 | 74001 | 52.0% [45.7, 58.0] | 50.0% [45.1, 54.9] | 5.9991° |
| 200 | 74002 | 50.6% [45.3, 56.1] | 52.9% [47.5, 58.2] | 5.9992° |
| 2000 | 74001 | 53.5% [42.8, 64.1] | 52.9% [47.7, 58.0] | 4.8185° |
| 2000 | 74002 | 50.8% [44.7, 56.8] | 52.7% [47.3, 58.0] | 4.8140° |

Mean absolute predicted path coefficients relative to truth fell from 52.6% to 2.0% for travel and from 38.6% to 1.9% for turn. These are projections onto the known path axis and steps. They do not measure the full rotation norm. For 2000 scenes, the mean signed response to reversal divided by the true change was 0.00099 for travel and −0.00040 for turn (ideal 1). Single-path sign accuracy was 51.9% and 49.8%. The intervals include chance for each paired ordering. Weak effects are still possible. Rescaling the predictions alone cannot repair their ordering.

## Context, texture and representations

| Scenes | Point error | Change after isolating views | Log-depth MAE | Change after isolating views | Log-depth change after retexturing |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 200 | 0.22386 | +0.00396 | 0.19492 | +0.00918 | 0.19614 |
| 2000 | 0.17564 | +0.00076 | 0.15668 | +0.00159 | 0.13026 |

In the larger arm, disabling cross-view attention increased point error by 0.43% (absolute change interval +0.00040 to +0.00114). Angular error changed by +0.0025° [−0.0044°, +0.0087°]. Anchor log-depth variation under support changes was 0.01291 with attention and below 0.00001 without it. Texture swaps moved predicted log depth substantially at identical geometry. The depth model uses some context but appears able to solve much of this task from individual pictures. The intervention still allows anchor subtraction and focal pooling at readout.

The normalized camera tokens respond to both motion and texture. In the 2000-scene arm, RMS changes for travel, turn and texture were respectively 0.137, 0.141 and 0.151 at initialization, 0.192, 0.179 and 0.177 at step 500, and 0.224, 0.209 and 0.206 at step 1000. Final signed contrasts agreed with other same-axis layouts only 54.7% and 53.1% of the time. In the smaller arm all three RMS changes grew to about 0.74 while rotation error increased. This summary of the last camera token cannot rule out usable information elsewhere in the network.

## Geometry breakdown

Final 2000-scene models averaged across both seeds. Visibility is the fraction of valid anchor points that reproject within a support frame at consistent depth, averaged over supports.

| Baseline | Turn per step | Visibility | Rotation error | Stationary error | Point error |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0.16 | 0.035 rad | 91.8% | 1.882° | 1.872° | 0.13568 |
| 0.16 | 0.145 rad | 79.4% | 7.752° | 7.754° | 0.17985 |
| 0.72 | 0.035 rad | 73.2% | 1.879° | 1.872° | 0.17861 |
| 0.72 | 0.145 rad | 70.1% | 7.752° | 7.754° | 0.20843 |

Within magnitude cells, the lower and upper visibility halves averaged 72.4% and 84.8% visibility. Point error was 0.19651 versus 0.15478. Angular error was 4.811° versus 4.821°. Overlap also varies with motion coupling and layout, so these are associations. None of the four cells shows a substantial angular advantage over a stationary predictor.

## Can the images reveal motion at all?

The [exploratory pixel control](stage1-pixels-28476/pixels.json) was added after the frozen models failed. It matched unique RGB values across images and estimated rotation from the transverse displacement of matched pixels. A median of 520 matches survived per anchor-support pair. All 3072 pairs count, including 24 with insufficient matches that received zero. The control assumes lateral motion and uses nominal focal length equal to image width. It receives no true pose or depth. The evaluator uses the known axis and step order for all methods.

| Measurement | Travel ordering | Turn ordering | Travel sign on one clip | Turn sign on one clip |
| --- | ---: | ---: | ---: | ---: |
| Frozen model, 2000 scenes | 52.1% | 52.8% | 51.9% | 49.8% |
| Median image displacement | 99.6% | 100% | 64.0% | 86.0% |
| Rotation-corrected travel and estimated turn | 100% | 99.6% | 90.2% | 99.6% |

The corrected single-clip sign intervals were 87.5–93.0% for travel and 98.8–100% for turn. Pairwise ordering is easier because the other component is held fixed. Exact colors persist in this renderer, which makes this control unsuitable as a real-image benchmark. Its success rules out a blanket claim that downsampling eliminated the relevant information in this panel. It cannot locate the failure within the network.

## Decision and next experiment

Before committing to larger pretraining, localize the loss of correspondence. Using the same frozen checkpoints, measure how often a patch retrieves its visible partner in a different view at the embedding and successive attention layers. Compare with the same-coordinate shortcut, random initialization and texture-shuffled controls. Stratify by displacement and account for occlusion and patch quantization. If patch matches are already good, inspect how camera tokens aggregate them. If the matches fail early, prioritize spatial resolution and matching supervision. Treat this as a proposed diagnosis. No additional training or policy selection occurred.

## Reproduction and resource record

- [Design](stage1-28470/design.json), [measurements](stage1-28470/measurements.npz), [all intervals and ablations](stage1-28470/summary.json), [pixel estimates](stage1-pixels-28476/pixel-paths.npz) and [protocol](stage1-protocol.md). Scope is this synthetic development distribution and two training seeds. No reserved validation, ETH3D, gallery or drone samples were used.
- From the clone with the project environment active, run `python -B -m omega_pilot.stage1_report research/stage1-28470` to reproduce the summary without model inference. Use `python -B -m omega_pilot.stage1_plot research/stage1-28470/summary.json` for the SVG. The unit tests recompute the summaries and check the direction and tie conventions.
- Frozen job 28470 at 1d2f0f9 used 125 seconds. RGB job 28476 at bf35411 used 15 seconds. Both ran on one CPU, 4 GB, def-jacobson, private scratch runs/stage1-28470 and runs/stage1-pixels-28476. Total 212,940 weighted seconds before decay. No GPU and no optimizer steps. The exact modules, packages and revisions are in each archive.
