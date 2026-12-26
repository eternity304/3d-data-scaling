# Reversing travel changes which turns cause direction errors

26 December 2026 · [Locked design](reversal-protocol.md) · [CPU controls](reversal-prepare-28638/manifest.json) · [Predictions and hashes](reversal-frozen-28641/manifest.json) · [Paired results](reversal-frozen-28641/summary.json)

**Both frozen VGGT-Ω releases estimated travel direction more accurately when the image motion from turning opposed the image motion from translation.** Reversing travel reversed the problematic turn sign. Opposing motion also made rotation estimates worse on average. Selecting examples on translation accuracy alone could therefore give the wrong ranking for joint camera success.

## Baseline performance

Each row covers the same 512 four-view clips, 1,536 moving anchor–support pairs and 16 fresh synthetic layouts. The last two rows share identical RGB inputs. We measure direct camera predictions relative to the predicted anchor. Direction must be within 15° of the signed translation and rotation within 2°. A joint pass requires both. Every predicted direction was defined. Depth controls are excluded from the baseline.

| Frozen weights and input | Mean rotation error | Rotation pass | Direction pass | Joint success |
|---|---:|---:|---:|---:|
| Original, native 512 | 1.92° | 66.21% | 79.17% | **838/1,536 (54.56%)** |
| Original, 416 | 1.97° | 67.06% | 78.19% | 825/1,536 (53.71%) |
| Reproduction, native 416 | 2.79° | 41.99% | 78.32% | 539/1,536 (35.09%) |

At fixed 416 inputs the original weights raised joint success by **18.62 percentage points** (paired 95% interval 14.52–23.05), with 0.82° less rotation error (0.66–0.97°). The direction difference was −0.13 points (−3.97 to +3.65). With original weights, going from 416 to 512 changed joint success by +0.85 points (−3.78 to +5.34). These are checkpoint and input comparisons. They cannot identify which training choices caused the differences.

An exploratory pair-by-pair check at 416 found 424 joint passes shared by both releases, 401 unique to the original and 115 unique to the reproduction. Of the 401 gains, 296 already passed direction and missed only rotation on the reproduction model. Splitting at the median parallax of 3.50°, joint success rose from 236 to 382 of 768 in the lower half and 303 to 443 in the upper half. The archived transition matrices use reproduction outcomes for rows and original outcomes for columns.

The [authors' reproduction note](https://github.com/facebookresearch/vggt-omega/blob/48b23c8ce72c9a8fcf987f0d7f43d8e4870759f6/reproduction.md) flags possible benchmark overlap for the original release. We use it here as an internal reference on newly generated scenes. The 416 reproduction remains the prespecified primary model. Neither model was trained or tuned on this panel.

## Does the failure reverse?

![Opposing and reinforcing motion by world travel sign for both checkpoints](reversal-frozen-28641/reversal.svg)

We kept the coordinate axes fixed and changed translation and rotation independently. Equal nominal signs reinforce displacement. Opposite signs partially cancel it. The following counts use the unchanged 416 reproduction checkpoint. Each row holds travel fixed, and each cell covers 384 pairs.

| World travel | Negative turn | Positive turn | Opposing minus reinforcing |
|---|---:|---:|---:|
| Positive, repeating the previous setup | 384/384 | 207/384 | +46.09 points |
| Negative, reversing travel | 228/384 | 384/384 | +40.63 points |

The positive-travel row replicates the [earlier diagnostic](factor-results.md) on fresh layouts. Previously those counts were 384 and 210. Across both directions, the gap was **43.36 points** (35.29–50.91). The independent camera-center calculation gave 42.97 points (34.77–50.65). Both signs met the primary criterion. No fixed preference for one world turn sign can by itself explain the pattern.

| Model and input | Opposing direction passes | Reinforcing direction passes | Gap in points (95% interval) |
|---|---:|---:|---:|
| Reproduction, 416 | 768/768 | 435/768 | 43.36 (35.29–50.91) |
| Original, 512 | 702/768 | 514/768 | 24.48 (18.62–30.34) |
| Original, 416 | 669/768 | 532/768 | 17.84 (12.63–23.05) |

The original weights reduced the direction gap by 25.52 points at fixed 416 pixels (18.23–33.07). They made more errors on opposing motion and fewer errors on reinforcing motion.

On the reproduction checkpoint, joint success was 32.81% opposing and 37.37% reinforcing, a difference of −4.56 points (−11.72 to +1.82). The corresponding original native difference was −3.13 points (−9.77 to +3.91). No joint advantage for opposing motion was established. All intervals use 5,000 paired resamples of whole layouts stratified by travel axis, seed 750901. Only the 416 reproduction direction contrast was primary.

## How much can image displacement and visibility explain?

The CPU stage verified identical anchor pixels within each triplet, at least 74 visible matches in every view and exact depth-assisted PnP success on all 4,608 pairs across both resolutions. We then used the additional 256 clips with altered scene depth. Each changed the turn sign while preserving travel, angular magnitude, focal ratio, layout and anchor. Selection used rendered geometry alone.

At the locked tolerance, 495/768 supports across all 16 layouts matched within ten normalized pixels of median displacement and ten percentage points of visibility at both resolutions. Average shifts were 65.9 and 66.8 pixels in 416-pixel units, and visibility was 77.5% and 79.0%, respectively. The depth control still had substantially greater median parallax on average, 11.11° versus 5.05°.

| Input | Depth control vs reinforcing passes | Layout-weighted direction gap | All three supports matched, exploratory |
|---|---:|---:|---:|
| Reproduction, 416 | 495 vs 301 of 495 | 39.41 points (31.49–46.77) | 39.95 (27.51–53.07) |
| Original, 512 | 495 vs 366 of 495 | 24.79 points (17.71–32.17) | 17.02 (10.09–24.34) |
| Original, 416 | 492 vs 367 of 495 | 24.01 points (16.75–31.27) | 20.71 (13.16–28.68) |

Each layout contributes equally to the gap, so it can differ from the pooled counts. Tightening both tolerances to 5 retained 309 pairs and a 37.52-point reproduction gap. Relaxing to 20 retained 636 pairs and a 43.31-point gap. The final column restricts to 111 four-view clips (333 support pairs) where every support met the locked tolerance. Only 30 of these pairs used the larger turn.

The difference survives approximate matching on these two image summaries. The intervention also changes depth, object size, texture pitch and parallax. The results cannot isolate an internal model mechanism or a direct effect independent of all geometry.

## Decision and replay

Keep separate direction, rotation and joint metrics in future data-value tests. Before assigning higher utility to a motion regime, compare its effect on both camera components in a controlled training intervention. For the next experiment, lock the separate readouts before selecting any data. Compare a random policy with a balanced motion policy at fixed training tokens and evaluate on disjoint layouts. Keep the synthetic diagnostic separate from real evaluation. Any scratch training belongs on Trillium.

Jobs 28638 at fba3a5e and 28641 at a1b2dff ran under def-jacobson. Scratch runs/reversal-prepare-28638 and runs/reversal-frozen-28641 contain the originals. The CPU archive stores design, scene scales, poses, geometry and solver errors. The frozen archive stores camera codes, extrinsics and intrinsics per checkpoint and input resolution, with software versions. Weights and images stay in private scratch. Replay from the repo root using the recorded environment, with no GPU or network.

```bash
source scripts/cluster-env.sh
module load python/3.11.5 cuda/12.9
source "$GEOMETRY_ROOT/venv/bin/activate"
python3 -B -m omega_pilot.reversal_report research/reversal-frozen-28641
python3 -B -m omega_pilot.reversal_plot research/reversal-frozen-28641/summary.json > /tmp/reversal.svg
```
