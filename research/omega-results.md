# Frozen VGGT-Ω on paired synthetic views

26 December 2026 · [Protocol](omega-diagnostic.md) · [Measurements](omega-frozen-28569/diagnostic.npz) · [Full summary](omega-frozen-28569/summary.json) · [Paired checks](omega-frozen-28569/paired.json)

**Camera estimates benefited from consistent textures across views, but mixed-motion accuracy remained limited.** Holding geometry and the anchor image fixed, changing support textures reduced pose success from 65/192 to 19/192. On intact clips, 101 of the 127 failures missed only the rotation criterion. This makes rotation the first target for further diagnosis.

![Frozen model retrieval and pose success under a paired texture intervention](omega-frozen-28569/diagnostic.svg)

## Primary comparison

The frozen 416 reproduction checkpoint saw 80 four-view clips and 80 paired texture swaps from 16 internal layouts. Each swap replaced all three support textures together. The support views retained their mutual texture consistency. We measured cosine retrieval at nine feature outputs and scored the model's direct camera predictions relative to its predicted anchor. The camera head sees all four views. We never supplied oracle matches or intrinsics to the model.

For shifts ≥52 pixels with at least half-patch support, the final inter-frame tokens retrieved the correct patch first **20.73%** of the time intact and **2.16%** after swapping. The paired gap was **18.57 percentage points** (95% interval 17.10–20.03). This is evidence of sensitivity to shared texture. The intervention also changes the appearance distribution across views, so it cannot isolate the mechanism in the camera head.

The 38,400 eligible queries include 11,871 from pure rotations. We pool queries within layout, then weight layouts equally. Intervals use 5,000 paired layout bootstrap draws, stratified by travel axis, seed 750901. The independent sampling units are the 16 layouts. The model scores 676 candidates per support. The [pilot](retrieval-results.md) has 64 and uses a different input resolution, so absolute top-one rates are not directly comparable.

| Intact far queries | Top one | Top five | Mean reciprocal rank | Mean pixel error |
|---|---:|---:|---:|---:|
| RGB | 43.17% | 58.15% | 0.505 | 107.24 |
| DINO | 44.06% | 62.32% | 0.528 | 33.36 |
| Inter-frame 4 | 46.24% | 61.71% | 0.538 | 32.83 |
| Inter-frame 11 | 44.53% | 59.37% | 0.518 | 37.60 |
| Inter-frame 17 | 27.76% | 43.15% | 0.353 | 40.46 |
| Inter-frame 23 | 20.73% | 36.10% | 0.285 | 48.67 |

The earlier inter-frame features localized points more accurately under this cosine readout. RGB had relatively high top-one accuracy and the largest mean distance error. A correct-cell rate alone misses the size of localization errors. All layers, both appearances and all three displacement bins are in the full summary. Comparisons beyond the primary contrast are descriptive.

## Camera outcomes

Success requires rotation error ≤2° and, for moving cameras, signed translation-direction error ≤15°. All moving directions were defined. Differences are intact minus swap, in percentage points.

| Motion | Intact | Swapped | Paired difference (95% interval) |
|---|---:|---:|---:|
| Mixed | 65/192 (33.85%) | 19/192 (9.90%) | 23.96 (18.23–29.69) |
| Narrow baseline, 0.16 | 24/96 (25.00%) | 8/96 (8.33%) | 16.67 (7.29–25.00) |
| Wide baseline, 0.72 | 41/96 (42.71%) | 11/96 (11.46%) | 31.25 (21.88–40.63) |
| Pure rotation | 33/48 (68.75%) | 8/48 (16.67%) | 52.08 (39.58–64.58) |

Mean mixed-motion rotation error was 2.60° intact and 4.11° swapped. Predicting identity gives 4.81°. The intact model reduced error by 2.21° (95% interval 1.89–2.55°). Median translation-direction error was 2.39° intact and 11.67° swapped. For pure rotation, the corresponding mean rotation errors were 1.72° and 4.46° versus 7.75° for identity.

**Secondary checks.** In mixed motion, 87/192 intact pairs passed rotation and 166/192 passed direction. Of 127 failures, 101 missed rotation alone, 22 missed direction alone and four missed both. At the wider baseline, all 96 directions passed. Every wide-baseline failure missed rotation.

The following exploratory breakdown counts passes among 48 intact pairs per row. Nominal turns are in radians per unit step.

| Baseline | Turn | Rotation | Direction | Both |
|---|---:|---:|---:|---:|
| 0.16 | +0.035 | 41 | 22 | 19 |
| 0.16 | −0.145 | 5 | 48 | 5 |
| 0.72 | +0.035 | 32 | 48 | 32 |
| 0.72 | −0.145 | 9 | 48 | 9 |

All 26 direction failures occur in the small-baseline, +0.035 condition. At −0.145 the model recovers every direction, yet only 14/96 rotations pass. Sign and magnitude vary together. These observations cannot distinguish a turn-size effect from motion direction or the interaction of rotation with translation. The stored angular errors also cannot tell us whether the model over- or under-rotated.

## Research decision

Use this checkpoint as a **partial positive control**. It beats identity on mean rotation error and benefits from intact textures. The [oracle experiment](oracle-results.md) and these readouts both caution against using final-token top-one accuracy as a stand-in for camera accuracy. Neither experiment estimates the causal effect of a training loss.

Before training, use a fresh, balanced synthetic panel crossing both signs of both turn magnitudes with zero, narrow and wide baselines. First check visibility, image displacement and calibrated oracle recovery on CPU. If the panel is well conditioned, compare frozen predictions with the same ground truth, retaining predicted rotations, translations and fields of view for signed error and calibration checks. Keep the texture control. A persistent failure on both signs with accurate oracles would motivate testing model calibration and domain transfer. A sign-specific effect would motivate investigating how turn and travel interact. Hold camera TDA and scaling until this distinction is clear.

## Offline replay and cost

Job 28569 ran on Tidewater under def-jacobson from 04:32:55 to 04:34:03 EST. Submission revision 7c85a89 and runtime revision [9660b03](omega-frozen-28569/revision.txt) differ only in the handoff. The [input manifest](omega-prepare-28531/design.json) and [protocol](omega-diagnostic.md) pin the checkpoint, upstream model and renderer. Scratch runs/omega-frozen-28569 contains the originals. The run used 68 B200 seconds (0.0189 GPU-hours), with peak allocated tensor memory 4,811 MiB. No training, real-data access or reserve use.

Run from the repository root with NumPy. Replay verifies the archived inputs and measurement hashes, exact RGB controls, per-layout retrieval, camera outcomes and the primary interval. The archive contains metric sums and pose errors. Recomputing features or decoding raw camera predictions would require new inference.

```bash
python3 -B -m omega_pilot.omega_replay research/omega-frozen-28569
python3 -B -m omega_pilot.omega_plot research/omega-frozen-28569/paired.json > /tmp/omega-frozen.svg
```
