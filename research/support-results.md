# Distinct views help a little, but no training group qualifies

26 December 2026. **Retire the current 417,352-parameter setup as the point-attribution proxy.** None of six training groups passed the [frozen development screen](support-protocol.md). One of 20 checkpoints cleared the per-seed requirements. Its paired seed missed the required 5% improvement over repeated anchors. The [registered attribution benchmark](transfer-protocol.md) remains unrun.

![Gain in anchor reconstruction over two repeated-image controls](support-29643/support.svg)

## What the controls establish

Each checkpoint saw 256 clips on 16 fresh layouts under six support conditions. All measurements use the identical anchor and only its predicted 3D points. Each clip contributes the mean Euclidean error over 64 patch centers at the training scale. We verified that the repeated-anchor errors were identical across the 16 motions of each layout.

- **20/20** checkpoints had lower mean error with three distinct views than with one genuine support repeated. This held separately for each choice of support.
- **13/20** beat the repeated anchor. Only seed 74001 trained on 200 layouts reached 5% (5.10%). Its paired seed reached 3.17%.
- **18/20** beat the mismatched-scene control. Sensitivity to the wrong scene can be much larger than the benefit of correct information. For example, the ten-texture group gained 6.00% against mismatched supports but only 0.12% against the repeated anchor.

Positive gains indicate lower error using three distinct supports. Percentages use the control as denominator. Rows aggregate the same seeds within each training group. The final two columns give 95% intervals on the absolute reduction in point error, in thousandths of the training unit, for the two primary comparisons.

| Group | Intact error | Gain vs anchor | Gain vs first support | Gain vs mismatch | Anchor interval × 1,000 | First support interval × 1,000 |
|---|---:|---:|---:|---:|---:|---:|
| 200 layouts | 0.17045 | 4.17% | 3.05% | 3.17% | [0.76, 14.41] | [4.21, 6.56] |
| 2,000 layouts | 0.13585 | 0.34% | 0.85% | 3.03% | [−1.22, 2.04] | [0.66, 1.72] |
| Random batches | 0.13341 | 0.90% | 0.75% | 2.96% | [−0.29, 2.60] | [0.57, 1.51] |
| Balanced batches | 0.13378 | 1.00% | 0.75% | 2.99% | [−0.24, 2.76] | [0.53, 1.57] |
| One texture | 0.25303 | 0.85% | 0.92% | 0.09% | [−1.51, 5.66] | [0.92, 3.77] |
| Ten textures | 0.17252 | 0.12% | 0.92% | 6.00% | [−1.09, 1.39] | [1.01, 2.26] |

Intervals use 5,000 paired bootstrap samples of whole layouts, conditional on the saved states. The groups share layouts and some share seeds. These counts do not represent 20 independent trials. The [full report](support-29643/report.json) retains seed values, the second and third support controls, log-depth and log-focal errors. Comparisons between different training studies are descriptive.

## Decision for attribution

The smaller error versus repeating a single support is reproducible across the six groups on this panel. It is insufficient evidence that the model triangulates correspondences. Repetition can itself affect attention and input statistics. In particular, the lowest intact mean error (random batches) improved only 0.90% over a repeated anchor. The group with the strongest percentage benefit (200 layouts) had substantially worse absolute reconstruction. Picking one favorable checkpoint after scoring would discard the seed consistency criterion.

Do not spend the 780 adaptations on these states. Prioritize a more capable proxy with demonstrated multiview use. A useful reference before training another proxy is to measure the released 416-pixel reproduction checkpoint with these same interventions, after fixing a compatible anchor metric and scale convention. A released checkpoint alone cannot provide the independently initialized runs required by v1. Keep camera attribution and large training on hold. These results concern this proxy and these synthetic scenes only.

## Provenance and replay

Tidewater CPU job 29643 at d1a3f8172e44aa33e5aec8e26110eea715e0911e under def-jacobson completed in 138 seconds with one CPU, billing 1,521 (209,898 weighted seconds before decay), exit 0. No training or GPU use. We verified every state hash and step against the [pretrain](pretrain-28447.json), [batch balance](balance-1656048/training.json) and [texture](texture-1656703/training.json) archives. Original outputs are in scratch runs/support-29643. The [manifest](support-29643/manifest.json) records the development seeds, model sources, axes and controls. The [compact measurement file](support-29643/errors.npz) has axes checkpoint, condition, layout, motion and metric. No locked check, query or final evaluation data entered the job.

With the scratch environment active, replay from the repository without checkpoints or a GPU.

```bash
source scripts/cluster-env.sh
folder=research/support-29643
python3 -B -m omega_pilot.support_report "$folder"
python3 -B -m omega_pilot.support_plot "$folder/report.json" > "$GEOMETRY_ROOT/support-replay.svg"
python3 -B -m unittest discover -s tests -p 'test_support*.py' -v
```
