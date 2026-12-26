# Is the ranking useful on another training run?

25 December 2026 · [Protocol](tda-protocol.md) · [Replication plan](tda-repeat.md) · [Results](tda/report.json) · [Reference check](bergson-reference.json)

**Decision.** Do not use the current trajectory ranking to select pretraining data. The ranking accurately described one optimizer trajectory. Changing only the order of training examples broke the prediction. The first cross-order run, all four additional runs and the four-order average failed the prespecified transfer screen. Earlier [camera studies](mixture-results.md) remain development diagnostics.

## LLM reference points

We reproduced EleutherAI's published GPT-2 WikiText measurements from the [Bergson retraining bank](https://huggingface.co/datasets/EleutherAI/bergson-wikitext-gpt2-leaderboard-bank). No GPT-2 training was run here. We checked three mean linear datamodeling scores (LDS), two query loss differences (QLD), their 95% intervals and the reported per-query values. The [verification code](../omega_pilot/bergson_check.py) reads the raw gradient-dot matrix and recomputes sums over removed examples. For MAGIC the bank already contains those sums.

| GPT-2 reference | LDS | Top-removal QLD in LM loss |
| --- | ---: | ---: |
| MAGIC, same seed | 0.9311 | 0.10012 |
| MAGIC, changed seed | 0.8294 | Not recomputed |
| Gradient dot product | 0.1559 | 0.01881 |

The benchmark asks two questions. For a given query, do predicted effects rank 100 random removal sets correctly? Does deleting the most helpful examples actually increase the query's loss? LDS averages the per-query Spearman correlations. QLD here follows the [published script](https://github.com/EleutherAI/bergson/blob/main/examples/gpt2_wikitext_leaderboard/qld_from_filters.py) and measures loss after top removal minus intact loss. Random removal is an additional control. The two tasks use different losses and datasets. The table validates the evaluation procedure and supplies context, without defining a target score for 3D.

## Local results

Our [MAGIC-style](https://arxiv.org/abs/2504.16430) scorer differentiates through all 32 AdamW steps of the final VGGT-Ω quaternion projection. Only order 42 supplies scores. One attribution unit is a four-view tuple. Training contains 256 tuples and evaluation contains 50 distinct held-out scenes. Each removal zeroes three tuple weights in place. This preserves the order and original denominator of every batch. Across six orders we replayed 174 distinct removal sets per order plus one intact schedule, sharing outcomes for repeated masks. All other model parameters remained frozen.

| Training order used to measure removals | Trajectory LDS | Gradient dot LDS | Cosine LDS | Wrong-query LDS | Trajectory QLD × 10⁶ |
| --- | ---: | ---: | ---: | ---: | ---: |
| 42, scoring order | 0.970 | 0.088 | 0.300 | 0.749 | 8.576 |
| 43, primary transfer | 0.056 | −0.137 | 0.057 | −0.038 | −1.049 |
| 44 | 0.047 | 0.270 | 0.194 | −0.067 | 0.276 |
| 45 | 0.035 | 0.292 | 0.219 | −0.082 | 1.706 |
| 46 | 0.219 | 0.169 | 0.238 | 0.148 | 3.630 |
| 47 | 0.125 | −0.015 | 0.194 | 0.046 | −3.088 |
| Measured changes averaged over 44–47 before ranking | 0.176 | 0.232 | 0.360 | 0.039 | 0.631 |

QLD is in squared chord loss, multiplied by one million in this table. Higher positive values indicate that removing the predicted proponents hurt the query. The mean intact loss on order 42 was 0.001387. Removing the top three increased it by about 0.62%. On order 43 the same deletion decreased loss on average.

- **Prediction.** Same-order trajectory LDS was 0.970 [0.951, 0.984]. The alternate order gave 0.056 [−0.114, 0.231]. Its paired advantage over dot was 0.193 [−0.022, 0.412].
- **Targeted deletion.** On order 43, trajectory QLD minus the random-removal cost was −1.061 × 10⁻⁶ [−1.746, −0.438] × 10⁻⁶. On the four-order average it was positive, but the paired advantage over the wrong-query control was only 0.064 × 10⁻⁶ [−0.219, 0.332] × 10⁻⁶.
- **Simple baseline.** On the four-order average, the cosine baseline exceeded trajectory LDS by 0.185 [0.011, 0.366]. This comparison is descriptive. Cosine has not passed an independent selection test.
- **Order sensitivity.** The measured deletion effects themselves had mean query Spearman 0.024 between 42 and 43. Across the six pairs among 44–47, mean agreement was 0.100, ranging from −0.086 to 0.325. Applying this diagnostic to the two public GPT-2 banks gave 0.881. This is our additional diagnostic. It does not isolate the reason for the difference across tasks.

Intervals use 10,000 paired bootstrap draws with seed 0, resampling removal sets for LDS and queries for QLD. They condition on the chosen orders, scenes and checkpoint. Repeated rankings share the same 100 masks. Only 177 of 256 candidate tuples appear in those random masks. Fifteen distinct tuples, all wide, occupy the 150 trajectory proponent slots. This concentration and the 0.749 same-order wrong-query score caution against interpreting high LDS as purely query-specific influence. The test remains limited to short head adaptation on reused synthetic development scenes.

## Numerical and resource checks

[Optimizer checks](tda/original/checks.json) found maximum weight disagreement of 6.94 × 10⁻¹⁸ versus PyTorch AdamW. The largest discrepancy across three central-difference directions and 50 queries was 1.80 × 10⁻¹³. The bank uses separate PyTorch optimizer runs. Independent ordinal ranks reproduced every individual-order LDS. All checks and the [full report](tda/report.json) can run without reloading the model.

| Slurm job | Git revision | Function | Allocation | Elapsed |
| --- | --- | --- | --- | ---: |
| 28378 | 12d502e | Scoring and first two orders | 1 CPU, 4 GiB | 14 s |
| 28380 | f1ccf40 | Four held-out orders | 1 CPU, 4 GiB | 10 s |

Both jobs used def-jacobson with billing 1521, totaling 36,504 weighted seconds before decay. No GPU allocation. Both used the original feature cache from [job 28370](regime-replay.md).

## Reproduction

With NumPy and Python 3.11 in the repository root, use the archived scores and losses. The [design](tda/original/design.json) stores original cache IDs, mask IDs and batch order. The [additional orders](tda/repeat/orders.json) reuse those masks. Neither the images nor weights are needed.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python3 -B -m omega_pilot.tda_report research/tda/original research/tda/repeat > /tmp/omega-tda-report.json
cmp /tmp/omega-tda-report.json research/tda/report.json
python3 -B -m unittest discover -s tests -p 'test_tda*.py' -v
```

For reference verification on the cluster, source scripts/cluster-env.sh and run the following in the [pilot environment](reproduce.md). To reconstruct a missing public file, append /resolve/REVISION/RELATIVE_PATH to the dataset URL in the [pinned manifest](bergson-reference.json). Check file hashes against the manifest. The GPT-2 tables remain in private scratch.

```bash
python3 -B -m omega_pilot.bergson_check "$GEOMETRY_ROOT/datasets/bergson-a9917de8"
```

The [CPU script](../scripts/tda.sbatch) takes no arguments for initial scoring and an original job ID for repeated orders. Use the existing archives by default. To rerun, follow the cluster dry-run and account rules in [AGENTS.md](../AGENTS.md). No additional runs are needed for this protocol.

## Research decision

Keep separate claims for explaining one realized trajectory and ranking data for a future run. For the latter, the target is an average over training randomness. Before another experiment, use these repeated outcomes to estimate how precisely the existing bank can identify that target, following the assumptions in [Vary et al.](https://arxiv.org/abs/2611.19451). Our repeated schedules are shared across subsets. Check that dependence before applying any variance correction. Keep gradient cosine as a reference baseline. Defer targeted selection, new camera interventions and GPU scaling.
