# How informative is fine-tuning a mature VGGT-Ω head?

26 December 2026 · [Protocol, including the exploratory follow-up](dose-protocol.md) · [Path statistics](dose-28430/summary.json) · [Direction statistics](direction-28432/summary.json)

**Use this experiment to diagnose adaptation sensitivity.** The released checkpoint has measurable local directions that reduce error on these references. The direction taken depends strongly on optimizer scaling, and increasing the distance can reverse the effect. A small synthetic fine-tune is a poor proxy for valuing pretraining examples.

The [reproduction report](https://github.com/facebookresearch/vggt-omega/blob/main/reproduction.md) describes training stages and an accelerated schedule. These details do not establish convergence on the original objective. A model close to a minimum of its full training objective may still have nonzero gradients on a new subset, task or scene. We test a 4,100-parameter projection with reset optimizer moments and one loss. We cannot infer the optimality of the whole network or the original optimizer state from this test.

## Actual training paths

![Rotation error change at six optimizer checkpoints for two learning rates. The right panel is magnified.](dose-28430/paths.svg)

We reused the [same policies and orders](eth3d-results.md). The primary comparison averages 32 balanced random assignments × 16 schedules. Both runs optimize the same squared chord loss. Numbers below are changes in mean all-pair rotation error from the frozen replay in degrees. **Negative is better.** The small-rate results are separate training runs. The four-view SLAM check uses eight cached windows of one clip and stays separate from the DSLR mean.

| AdamW update | Synthetic | Four-view SLAM | Courtyard | Office | Pipes | DSLR mean |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 step at 1e−5 | −0.02489 | −0.00697 | +0.02746 | +0.00007 | −0.04478 | −0.00575 |
| 4 steps at 1e−5 | −0.09740 | −0.02700 | +0.11723 | +0.02993 | −0.10578 | +0.01379 |
| 32 steps at 1e−5 | −0.73328 | −0.20482 | +1.05637 | +1.05444 | +1.35587 | +1.15556 |
| 32 steps at 1e−7 | −0.00787 | −0.00224 | +0.00847 | −0.00049 | −0.01518 | −0.00240 |

The frozen mean on the three DSLR scenes was 1.32404° with the [orthogonalized angle check](eth3d-protocol.md). The original rate helped the three-scene average at steps one and two. By step four it hurt. At the smaller rate, 720 of 736 runs improved the three-scene mean at step 32, yet all 736 hurt courtyard. Across both rates none of the six sampled checkpoints in any run improved the synthetic mean and all three DSLR scenes together. The SLAM clip improved at the original rate even as all three DSLR scenes deteriorated. This rules out describing the outcome as uniform failure on real images. Frame count, capture geometry and domain still covary.

## Distance along the final update

For the balanced random group, moving 1% toward the final head changed the DSLR mean by −0.00043°. Actually fitting for 32 steps at 1% of the learning rate changed it by −0.00240°. At 5% interpolation the mean change was already +0.00109°. The median final displacement was 0.01403 in weight norm versus a starting norm of 0.82826. Small parameter displacement can produce appreciable angular drift.

Moving the full distance in the opposite direction also hurt the mean (+0.95679°). Gaussian directions matched to the same parameter lengths increased mean error by +0.04201°, much less than the trained directions (+1.15556°). This comparison controls Euclidean distance only. Parameter directions can differ in their effect on predicted rotations. A shared median update length gave +1.16010° for the trained directions. Shrinking displacement matters, yet there is also a strong directional effect.

## Exploratory separation of batch size and scaling

The initial comparison confounded full-batch descent with minibatch AdamW. We subsequently crossed batch size and coordinate scaling. At the first step with reset moments and zero decay, AdamW uses a direction proportional to −g / (|g| + 1e−8). Both methods used the same synthetic gradients. We normalized every direction to the median observed AdamW first-step length, 0.00063936. Each entry counts a decrease in synthetic mean **and** all three DSLR errors. The clip is outside this criterion. Full-batch directions have no order variation and are counted once per selection.

| Gradient and transform | Favorable derivative | At 1% of first-step length | At full first-step length |
| --- | ---: | ---: | ---: |
| Minibatch, raw descent | 496/512 | 496/512 | 153/512 |
| Minibatch, AdamW | 0/512 | 0/512 | 0/512 |
| Full batch, raw descent | 32/32 | 32/32 | 2/32 |
| Full batch, AdamW | 0/32 | 0/32 | 0/32 |

At the tiny step length, minibatch raw descent changed mean DSLR error by −0.000239°, including −0.000028° on courtyard. AdamW changed the mean by −0.000088° while increasing courtyard error by 0.000263°. The effect on courtyard changes sign with coordinate scaling at fixed minibatch and length. Even raw descent loses most joint improvements at the larger length. This is a local mechanism check. It does not establish that SGD outperforms AdamW over training.

Absolute improvements at this scale should be interpreted cautiously given finite-precision calibration, repeated queries and three scenes. These are counts of matched computations, not independent trials. No training example was selected with real gradients. The ten remaining ETH3D scenes and the gallery test layouts were excluded.

## Next decision

Keep the frozen reference. Before spending more on end-of-training perturbations, test whether attribution predicts gains at **different points in one controlled learning trajectory**. The [published model files](https://huggingface.co/facebook/VGGT-Omega/tree/main) do not provide a matched sequence of intermediate 416 checkpoints. A feasible proxy is a small trainable probe on frozen representations, with independent real training, scoring and validation scenes. Save weights and optimizer state at early, middle and late stages, compare matched data choices from the same state and first verify the probe improves over its own baseline. Keep separate the question of whether it beats the pretrained model. This would measure probe learning, with pretraining-scale claims deferred.

## Reproduction and checks

From the repository root under Python 3.11 and NumPy 1.26.4, use the archived measurements without a cluster allocation.

```bash
python3 -B -m omega_pilot.dose_analysis research/dose-28430
python3 -B -m omega_pilot.direction_analysis research/direction-28432
python3 -B -m omega_pilot.dose_figure research/dose-28430/summary.json > /tmp/omega-dose.svg
python3 -B -m unittest discover -s tests -p 'test_d*_archive.py' -v
```

All standard-rate endpoints matched job 28415 weights within the locked tolerances. The largest checked directional finite difference discrepancy was 1.23 × 10⁻⁹. Both DSLR endpoints matched the previous angular sensitivity check within 1e−8°. The direction control independently reconstructed initial AdamW update norms, derivatives and errors. Inputs, settings and seeds are recorded in [the design](dose-28430/design.json) and [control audit](direction-28432/audit.json).

Job 28430, revision 87f9a32, used [dose.sbatch](../scripts/dose.sbatch) and 60 CPU seconds. Job 28432, revision 606b967, used [direction.sbatch](../scripts/direction.sbatch) with argument 28430 and seven CPU seconds. Both used def-jacobson, one CPU, 4 GiB and no GPU. Combined 101,907 weighted seconds before decay. Full output directories in private scratch are runs/dose-28430/replay and runs/direction-28432/replay. To regenerate after a budget check, use sbatch --test-only --account=def-jacobson before submission and supply the new dose job ID to the second script.
