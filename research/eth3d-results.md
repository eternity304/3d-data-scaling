# A three-scene ETH3D pose reference

26 December 2026 · [Scope and protocol](eth3d-protocol.md) · [Measurements](eth3d-28417/summary.json) · [Replay](eth3d-replay.md)

**Keep the pretrained VGGT-Ω checkpoint as the real-data reference.** On these three scenes, all 46 synthetic selection policies increased rotation error after adaptation. Every individual order showed the same direction. Improvements on the synthetic development queries did not carry over.

## Frozen checkpoint

We used the [VGGT-Ω reproduction checkpoint](https://github.com/facebookresearch/vggt-omega/blob/main/reproduction.md) and [released camera evaluation](https://github.com/facebookresearch/vggt-omega/tree/48b23c8ce72c9a8fcf987f0d7f43d8e4870759f6/eval) on [ETH3D high-resolution DSLR](https://www.eth3d.net/datasets). The public training split provides reference poses. We used these photographs only for evaluation. Ten official views per scene, one joint inference per scene, 45 unordered pairs each. The labels are camera-from-world transforms. The translation column reports angular direction error. AUC integrates the cumulative distribution of the larger rotation and translation error, in percent.

| Scene | Rotation ↓ | Translation ↓ | AUC@3 ↑ | AUC@30 ↑ |
| --- | ---: | ---: | ---: | ---: |
| Courtyard | 1.967° | 3.368° | 38.52 | 88.81 |
| Office | 1.307° | 5.442° | 20.00 | 83.48 |
| Pipes | 0.694° | 1.396° | 71.85 | 96.52 |
| Three-scene mean | **1.323°** | **3.402°** | **43.46** | **89.60** |

These are development references. The 135 pairs share cameras. The three scenes were chosen deliberately before inference. Comparing these values directly against the paper's aggregate across all scenes would confound scene composition with performance. No depth results were computed. Input preparation had staged 13 sets when the scope narrowed. The current code and the actual model run use only the three above. The other ten remain outside inference, scoring and training.

## Does synthetic selection help?

Policies used [job 28405 scores](specificity-results.md) on separate synthetic development scenes. All chose one of two four-view tuples for each of 128 synthetic training scenes. Matched policies chose eight wide and eight narrow per pool. The all-narrow and all-wide rows are contextual controls. Only the last quaternion projection was updated. The budget was 32 AdamW steps in each of 16 new training orders. Lower rotation error is better.

| Policy | Courtyard | Office | Pipes | Mean |
| --- | ---: | ---: | ---: | ---: |
| Frozen | 1.967 | 1.307 | 0.694 | 1.323 |
| Random, mean of 32 | 3.024 | 2.360 | 2.052 | 2.478 |
| Geometry | 3.045 | 2.387 | 2.068 | 2.500 |
| Activation cosine | 3.000 | 2.340 | 2.054 | 2.465 |
| Gradient cosine | 3.021 | 2.349 | 2.051 | 2.474 |
| Gradient dot | 3.070 | 2.364 | 2.084 | 2.506 |
| TracInCP | 3.059 | 2.355 | 2.075 | 2.496 |
| TRAK adaptation | 3.058 | 2.376 | 2.089 | 2.508 |
| Trajectory derivative | 3.059 | 2.366 | 2.093 | 2.506 |
| Diagonal SOURCE | 3.071 | 2.363 | 2.088 | 2.507 |
| EK-FAC | 3.067 | 2.362 | 2.082 | 2.504 |
| ASTRA, GGN CG and Hessian CG | 3.070 | 2.366 | 2.084 | 2.507 |
| All narrow | 2.768 | 2.033 | 1.995 | 2.266 |
| All wide | 3.079 | 2.401 | 2.103 | 2.528 |

ASTRA and both CG methods chose identical assignments under the matching constraint. Activation cosine improved over random by 0.014° on average but lost on pipes. Gradient cosine improved by 0.0045° and its order interval includes zero. The random policy mean was **1.156° worse than frozen**. The adaptation effect dominated the choice between matched policies. No method is promoted from three scenes.

## Checks and limits

- [Transfer check](eth3d-28417/transfer.json). On the 64 synthetic development queries, each of the 736 fitted heads reduced mean squared chord loss and mean angle. Including all six pairs per four-view tuple, mean rotation error across these heads fell from 3.684° to 2.951°. These are the queries used for selection. On ETH3D all 2,208 scene × policy × order comparisons worsened, with a minimum increase of 0.705°. These counts describe repeated comparisons on three scenes, not independent samples.
- [Numerical audit](eth3d-28417/audit.json). Frozen CPU replay matched GPU rotation matrices within 2.1 × 10⁻⁷ per entry. Replaying the original head changed mean rotation error by about 0.00001°. Restoring orthogonal rotations before an independent angular check yielded 1.324° for frozen and 2.480° for random. All 2,208 differences retained their sign. The small calibration self-errors documented in the protocol cannot explain the deterioration.
- Synthetic and real queries differ in content, frame count, aspect ratio and motion. The check establishes a failure of this adaptation recipe to transfer to these scenes. It does not identify the cause or invalidate attribution generally. Next isolate the frame-count change on synthetic development scenes and examine head drift using cached features before considering another GPU pass. Keep the reserve and gallery closed.

## Resources

CPU preparation 28415 (4eeacef) on def-jacobson consumed 93 seconds × 1521. GPU extraction 28417 (8afa964) used one B200 for 62 seconds × 21300, about 0.0172 GPU-hours. Combined charge was 1,462,053 weighted seconds before decay. Peak allocated GPU memory was 5,245 MiB. The first scene cache appeared after 54.1 seconds and the last after 54.3 seconds. Loading and first-pass costs dominate this small job. Reuse the three private caches. Postprocessing was offline on CPU.
