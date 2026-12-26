# Which scenes should get wider views?

25 December 2026 · [Protocol locked before submission](balanced-protocol.md) · [Summary](balanced-28355/summary.json) · [Input manifest example](balanced-28355/inputs-0.json)

**Decision.** Keep the AdamW update predictor for a stricter test of query specificity. Defer large-scale training. Its advantage was consistent in direction across four scene pools but averaged just **0.000944°** over a camera-yaw rule. A small gain on a nearly linear last-layer update gives little guidance on the cost or performance of full pretraining.

## What changed

The [first pilot](pilot-results.md) left open whether a score was just counting wide views. In the new run, every batch contained the same four scenes and exactly two wide and two narrow tuples per arm. Swapping the supporting views preserved anchors and view counts. We varied which scenes received wide views. Wider baselines still changed overlap, yaw and content together.

The target was camera rotation on four development scenes per pool. We used four separate scoring scenes to compute the query gradient. The matched predictor uses the training gradients at the starting weights to simulate the parameter decrease in the specified batch order, including AdamW's moments. It projects that decrease onto the scoring gradient. The actual four updates recompute gradients as weights change. Predictions were saved before evaluating the arms.

Each of four fresh pools contained 16 training scenes. We ran 24 complementary pairs per pool in both forward and reverse batch order, under two optimizers. This gives 768 independent parameter resets, but only **four separate scene pools**. The 192 comparisons per optimizer share scenes, and reversing order reuses each assignment. The official 416 model supplied the features. Only the final quaternion projection was trainable, with 4,100 parameters including biases. No depth, translation or full-model training claim follows.

## Primary endpoint

For each comparison, excess error is the chosen arm's mean rotation error minus the smaller error of the two arms. Zero means the choice was optimal. A predicted tie incurs half the gap. The table gives four-step AdamW results on development scenes, averaging over both orders and weighting pools equally. One millidegree (m°) is 0.001°.

| Rule | Correct direction | Mean excess error (m°) |
| --- | ---: | ---: |
| AdamW update predictor | 75.0% | 0.295 |
| Same predictor using next pool's queries | 67.7% | 0.404 |
| Random choice, expected | 50.0% | 1.131 |
| Larger ground-truth yaw | 50.5% | 1.239 |
| Higher co-visibility | 46.4% | 1.526 |
| Raw gradient dot product | 31.8% | 1.866 |
| Larger rotation gradient norm | 30.7% | 1.914 |

The matched predictor reduced excess error by 76.2% against the best prespecified query-free heuristic (yaw) and 74.0% against expected random choice. Those percentages concern **selection mistakes**. Overall rotation error averaged 2.499° across arms, and the average absolute difference within a pair was only 0.002262°. Even a perfect selector could gain only half that gap over random choice.

| Pool | Matched (m°) | Yaw (m°) | Next pool's queries (m°) |
| --- | ---: | ---: | ---: |
| 0 | 0.053 | 0.467 | 0.590 |
| 1 | 0.569 | 0.601 | 0.376 |
| 2 | 0.164 | 3.258 | 0.068 |
| 3 | 0.392 | 0.630 | 0.582 |

The predictor passed the prespecified screen of 20% lower average excess error and wins in at least three pools against the same best heuristic. **Pool 2 contributed 82% of the total gain.** Removing one pool at a time gave gains from 0.228 to 1.248 m°. These are sensitivity checks, not confidence bounds. The matched score beat the next-pool control on average but only in two pools. The development advantage from using the designated scoring set remains uncertain.

## Diagnostics and alternative explanations

- **Training horizon matters.** After one AdamW update, matched prediction scored 95.3% on scoring scenes but 43.8% on development scenes. The corresponding four-step accuracies were 88.5% and 75.0%. Step one has only three possible complementary splits per active batch.
- **Order matters.** Reversing the four batches flipped the development winner in 43 of 96 AdamW pairs. In a [post hoc CPU replay](balanced-28355/sensitivity.json), applying the predictor for the wrong order raised mean excess error from 0.295 to 0.969 m°. Averaging the two predicted scores before choosing one fixed arm gave 0.477 m°. This argues for evaluating the sampler jointly with its update schedule.
- **Query identity is a weaker signal.** Replacing each scoring pool by each of the other three gave 0.346 m° on average. Scoring and development scenes are independent draws from the same generator. No special semantic relationship exists within a pool.
- **SGD is a local positive control.** On development after four steps the matched predictor, raw dot product and other-pool predictor all chose every winner. Gradient norm reached 99.0%. SGD offered little room to establish a query-specific contribution. Step sizes differ between optimizers.
- **Numerical sensitivity.** Recomputing forecasts and updating the projection in float64 with the same frozen features changed mean AdamW excess error from 0.294644 to 0.294599 m°. A separate CPU replay of the original precision reproduced the saved predictions and outcomes byte for byte. Across all tuples the largest CPU versus full forward starting-angle discrepancy was 0.00000549° or less.

## Exploratory question · does matching the query baseline help?

After viewing the primary results we split the scoring scenes into two narrow and two wide tuples. We computed forecasts separately and tested each against the two development scenes of either baseline. The [cross-over record](balanced-28355/query-views.json) reuses the original four-step AdamW outcomes. No new training or GPU job was required.

| Development cameras | Same baseline (m°) | Opposite baseline (m°) | Mixed scoring set (m°) |
| --- | ---: | ---: | ---: |
| Narrow | 0.224 | 0.423 | 0.259 |
| Wide | 0.366 | 1.178 | 0.697 |

Matching the baseline beat the opposite baseline in all four pools for both evaluation regimes. This is the most useful **new hypothesis**, with a clear possible confound. Each scoring and development scene was observed at just one baseline, so camera regime and scene identity changed together. Two examples per stratum are insufficient for a robust estimate. The mixed scoring set uses four examples. The two stratified outcomes reuse the same interventions.

### Same-scene check using another pool's cached inputs

The cache also has both camera regimes for every training scene. We used those paired inputs from the next pool in cyclic order as queries for the current pool. For example, the projection trained on pool 0 was scored with the first eight scenes of pool 1 and evaluated on the remaining eight. Each comparison used the **same eight scoring scenes and same eight evaluation scenes** under both baselines. We then swapped the two halves. Only the current pool's training scenes entered its optimizer. This reuses data across comparisons and after the primary analysis. It is a sensitivity check, not independent replication.

[Results](balanced-28355/crossover.json) give excess rotation error in millidegrees. Lower is better.

| Evaluation cameras | Scoring and evaluation split | Matching | Opposite | Pools favoring matching |
| --- | --- | ---: | ---: | ---: |
| Narrow | First half scores | 0.388 | 0.213 | 1/4 |
| Narrow | Second half scores | 0.099 | 0.215 | 3/4 |
| Wide | First half scores | 0.093 | 0.677 | 4/4 |
| Wide | Second half scores | 0.063 | 0.446 | 3/4 |

The symmetric matching hypothesis weakened. For narrow evaluation, the average direction reversed with the split. Wide scoring yielded lower average excess error on wide evaluation in both splits. That pattern is also consistent with wide views providing stronger scoring gradients for both tasks. It merits a prospective comparison of a fixed wide-only rule with a rule that switches according to the evaluation regime.

**Next test.** Lock fresh paired scoring and development scenes with identical scene counts per regime. Compare the two scoring rules above with mixed scoring and an order-aware predictor that uses training data alone. Estimate the interaction between scoring and evaluation baseline at the pool level. Report the absolute benefit in degrees and compare with natural multiview imagery before scale-up. Keep existing caches for method development and CPU diagnostics.

## Audit and cost

Slurm job 28355 ran from revision [120bf76](balanced-28355/revision.txt) on one B200 under def-jacobson. It completed in 111 allocated seconds (0.03083 B200-hours). Feature extraction took 104.35 s. CPU projection replay took 0.40 s in the job. PyTorch peak allocated GPU memory was 5,766 MiB. The same environment and checkpoint as the [first pilot](reproduce.md) were used. Raw arrays are [forecasts](balanced-28355/predictions.json) and [per-scene outcomes](balanced-28355/outcomes.json), with whitespace compacted. Each forecast row specifies pool, order and optimizer. The matching outcome row contains scoring scenes first, then development. Use [the deterministic assignments](../omega_pilot/balance.py) to recover scene IDs.

From the clone, regenerate the main summary without external dependencies or GPU time.

```bash
python3 -B -m omega_pilot.balanced_analysis research/balanced-28355
```

To re-evaluate the projection from scratch-resident features, activate the [pilot environment](reproduce.md) including upstream PYTHONPATH. Use a new output directory. Do not submit a GPU job for these commands.

```bash
cache="$GEOMETRY_ROOT/runs/balanced-28355"
out=$(mktemp -d "$GEOMETRY_ROOT/runs/cpu-replay.XXXXXXXX")
python -B -m omega_pilot.balanced_run --from-cache "$cache" "$out"
python -B -m omega_pilot.sensitivity "$cache"
python -B -m omega_pilot.query_views "$cache"
python -B -m omega_pilot.crossover "$cache"
```

The four cache files contain model-derived features and projection weights. They remain private on scratch. If lost, scripts/balanced.sbatch rebuilds them using the pinned source and checkpoint. Check fair share before considering another allocation.
