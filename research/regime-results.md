# Does scoring need to match the evaluation cameras?

25 December 2026 · [Prospective protocol](regime-protocol.md) · [Recorded results](regimes-28370/summary.json) · [Replay instructions](regime-replay.md)

**Decision.** Keep always-wide as a simple reference. We did not establish a practical advantage for switching scoring views with the evaluation regime. The lowest average selection error came from the order-aware control using the training candidates themselves. The next study should test how much independent query data actually adds.

## Primary result

We held each scene and anchor fixed, then varied the supporting cameras. Matching the scoring baseline to the evaluation baseline saved **0.000022°** of rotation error on average over always using wide scoring views. Matching won in three pools and lost in five. The exact two-sided sign test gave p = 0.727. The descriptive whole-pool bootstrap interval for the mean saving was −0.000059° to +0.000122°. Leaving out one pool at a time gave means from −0.000018° to +0.000042°.

The mean fell below the 0.0001° screening threshold. Neither direction met the prespecified decision rule. This leaves uncertainty about small effects. It does not demonstrate equivalent policies.

## What was measured

One B200 extracted 512 four-view inputs from 256 new synthetic scenes. Each of eight disjoint pools had 16 training, eight scoring and eight evaluation scenes, all observed at both baselines. We froze VGGT-Ω 416 except for the final 4,100 quaternion projection parameters. We predicted how four AdamW updates would move the parameters using initial gradients and the actual batch order. We then replayed 768 separate update sequences on CPU with recomputed gradients. That count comes from eight pools, 24 pairs per pool, two arms and two batch orders. The eight pools are the units for uncertainty.

The choice is between two ways to assign the same training scenes to narrow and wide view sets. Each batch contains two of each. The scores are evaluated by the rotation error above the better of the two trained arms, averaged over scenes, assignments, orders and pools. Smaller is better. A millidegree (m°) is 0.001°. The mean underlying rotation error was 2.465°. Even an oracle could save only 0.000903° over random choice in this setup.

| Scoring policy | Narrow evaluation (m°) | Wide evaluation (m°) | Equal-weight mean (m°) | Correct direction |
| --- | ---: | ---: | ---: | ---: |
| Training candidates only | 0.272 | 0.088 | 0.180 | 75.7% |
| Match evaluation | 0.313 | 0.212 | 0.262 | 70.6% |
| Always wide | 0.357 | 0.212 | 0.284 | 70.4% |
| Mixed | 0.391 | 0.432 | 0.412 | 62.6% |
| Always narrow | 0.313 | 0.582 | 0.447 | 61.3% |
| Random, expected | 0.478 | 1.327 | 0.903 | 50.0% |

**Why the advantage is small.** For wide-view evaluation, matching and always-wide select exactly the same arm. For narrow evaluation alone, switching to narrow scoring saved 0.044 m° on average. Equal weighting halves that result. Forward batch order slightly favored always-wide by 0.008 m° and reverse order favored matching by 0.053 m°.

**Secondary question.** Wide scoring beat narrow scoring for wide evaluation in seven of eight pools, by 0.370 m° on average. The interaction, defined as the sum of the two regime-specific benefits of matching over using the opposite baseline, was 0.414 m° and positive in seven pools (two-sided sign p = 0.070). This supports investigating dependence on the evaluation regime. It cannot establish that switching beats always-wide. Camera spacing, relative rotation and visibility still change together.

## Why did training-only scoring do well?

The training-only control estimates a target gradient from all 32 candidate view sets in the training pool, common to both arms. It needs no labels from independent scoring scenes. It still uses the same optimizer simulation. It averaged 0.082 m° less excess error than matching and won six of eight pools against matching. Its larger scoring budget is a competing explanation.

The [post hoc budget check](regimes-28370/budget.json) reuses the locked arm outcomes. Each column below uses eight distinct scenes with four narrow and four wide configurations. We enumerate all 70 ways to allocate those configurations, **averaging the costs of separate decisions**. For the 16-scene sources we average the first and second groups of eight. Alternate-pool inputs come from the next pool's training scenes, cycling at the end.

| Eight-observation scoring source | Mean excess error (m°) |
| --- | ---: |
| Same training pool | 0.229 |
| Another pool's training scenes | 0.273 |
| Independent scoring scenes | 0.328 |

The same-pool score beat independent mixed scoring in seven pools and alternate-pool scoring in six. Giving the independent mixed policy all 70 assignments improved its average compared with the single locked mix. These comparisons depend on which scenes make up each group. They were chosen after seeing the primary results. They do not establish a causal benefit of reusing training scenes. No additional training or accelerator use was needed.

## Integrity and limitations

- The [source revision](regimes-28370/revision.txt) and protocol were committed before extraction. Forecasts were saved before fitting. Predictions were separated from evaluation features. Scene IDs and anchor hashes were checked for all pairs.
- The largest starting-angle difference between full model and CPU replay was 0.00000573°. The second CPU replay exactly reproduced the [forecast](regimes-28370/predictions.jsonl) and [outcome](regimes-28370/outcomes.jsonl) files. A separate NumPy implementation recomputed each pool's selection cost from chosen arms.
- Slurm job 28370 completed under def-jacobson in 126 allocated seconds (0.035 B200-hours). The [extraction log](regimes-28370/complete.json) records 119.36 seconds and 5,766 MiB peak PyTorch allocation. All subsequent analyses used CPU. No model weights or activation tensors were committed.
- These tiny errors concern a short adaptation of the rotation projection. They provide no direct estimate of full pretraining savings or natural-scene transfer. Matching assumes the evaluation regime is known. The training-only control has access to both candidate configurations before training.

## Do we need a pool-specific target?

A [second exploratory control](regimes-28370/reference.json) substitutes each other pool's full training gradient for the local one. Here each target averages the gradients of rotation angle on 32 training configurations. All training updates and evaluation labels stay fixed. Matrix rows identify the adapted pool and columns are scoring sources 10–17. We average costs across seven external sources, with no selection of the best source.

Across 28 distinct pool pairs, target-gradient cosine similarity averaged 0.99906 (range 0.99682–0.99981). Using an external target increased mean excess error from 0.180 to 0.232 m°. The local target won in six pools. Nearly parallel gradients can still disagree on the ranking of closely spaced arms. The small average penalty suggests much of the signal is shared. The generator's common left-to-right translation pattern and yaw toward the optical axis are possible explanations, alongside shared model biases.

**Next discriminating experiment.** Vary the translation axis, yaw direction and focus geometry in tested CPU fixtures. Compare the current path with mirrored, vertical and independently rotated paths while controlling for overlap and baseline. Lock a test of how gradient similarity and the local-versus-external selection gap change. Validate camera conventions and identify a small calibrated real-scene control before spending additional fair share.
