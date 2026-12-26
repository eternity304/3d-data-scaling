# VGGT-Ω pilot 01 · view selection after four updates

25 December 2026, Toronto • [Locked protocol](pilot-protocol.md) • [Reproduction](reproduce.md) • [Measurements](runs)

**Decision: keep the experimental harness and defer scale-up.** The raw training-to-query gradient dot product failed to consistently predict which four-view training sets would give lower rotation error under AdamW. On fresh scenes the score predicted all eight rotation contrasts under SGD, but the training gradient norm alone did equally well. We have no evidence here of a reliable incremental advantage from conditioning the selection on query scenes.

## What ran

The official 416 reproduction checkpoint loaded strictly with 1,143,814,185 parameters. We froze the backbone and all but the last camera linear layer and last depth convolution. Those modules contain 13,337 parameters, including camera rows for translation and field of view that receive no signal from this objective. The two supervised objectives were relative rotation and scale-aligned depth. This is a test of **local adaptation of the output layers**. It cannot establish which data were responsible for original pretraining.

Each study generated 16 training scenes with two alternative four-frame observations per scene. Each assignment used every scene once. Its complement substituted the other observation of each scene. Both started from identical weights and empty optimizer state. We predicted the better assignment using four disjoint scoring scenes before fitting any arm. We then measured the outcome on the scoring scenes and four additional development scenes. The fresh study changed scene seeds, masks and training order seeds, sharing cached features and predictions between its two optimizers.

Eight mask pairs plus four repeated pairs under a second order made 24 arms per condition. Three conditions yielded **72 arms**, 288 scheduled updates and 12 additional exact replay updates. Count eight contrasts per condition, averaging order repeats within each pair. The two fresh conditions share assignments and queries. All data are procedurally textured planar surfaces with known poses and z-depth. No natural-image or original pretraining data were used.

## Did the predictions work?

Each cell counts correct directions out of eight paired contrasts. A hit means the higher-scoring training assignment yielded lower error. Visibility favors greater co-visibility. The norm is the magnitude of the training gradient alone. None of the four columns had ties. The linked summaries include other controls, ties, correlations and all signed contrasts.

| Scoring scenes | Error | Dot product | Cosine | Norm | Visibility |
| --- | --- | ---: | ---: | ---: | ---: |
| [Initial AdamW](runs/28342-adamw/summary.json) | Rotation | 1 | 2 | 2 | 3 |
| Initial AdamW | Depth | 5 | 8 | 4 | 5 |
| [Fresh AdamW](runs/28347-adamw/summary.json) | Rotation | 7 | 7 | 7 | 1 |
| Fresh AdamW | Depth | 1 | 2 | 5 | 3 |
| [Fresh SGD](runs/28347-sgd/summary.json) | Rotation | 8 | 8 | 8 | 0 |
| Fresh SGD | Depth | 8 | 5 | 4 | 4 |

The primary AdamW rotation result changed from 1/8 to 7/8. Its paired rank correlation changed from −0.33 to +0.86. On the development scenes the same predictor went from 2/8 to 6/8. We should not reverse the score based on the first result or select it based on the second.

The initial 8/8 depth cosine result was an exploratory observation among multiple comparisons. It fell to **2/8** on fresh AdamW data, both on scoring and development scenes. The initial apparent success did not replicate.

On fresh SGD, dot products gave 8/8 for both metrics on both query sets. The rotation norm baseline made exactly the same eight directional predictions. Even the fixed shuffle gave 7/8 on scoring depth. The dot product is a local approximation for SGD, and these very short updates provide a useful positive control. They do not show that the score predicts large interventions. AdamW and SGD also used different learning rates. Only the fresh dataset received both optimizers.

## Are the differences large enough to matter?

Means below weight configuration pairs equally. The gap is the mean absolute difference **between the two trained arms** after averaging repeated orders. Depth AbsRel uses one fitted multiplicative scale across four views. A lower value is better.

| Scoring scenes | Rotation before → after | Rotation gap | AbsRel before → after | AbsRel gap |
| --- | ---: | ---: | ---: | ---: |
| Initial AdamW | 3.2073° → 3.1302° | 0.00365° | 0.278557 → 0.277995 | 0.0000206 |
| Fresh AdamW | 3.1942° → 3.1168° | 0.00362° | 0.316538 → 0.316250 | 0.0000078 |
| Fresh SGD | 3.1942° → 3.1620° | 0.01425° | 0.316538 → 0.316510 | 0.0000039 |

Every arm reduced mean errors on both query pools relative to the starting checkpoint. Most of that improvement occurred regardless of which views were selected. This matters for policy evaluation. A score can pick the better arm and still provide very little additional practical value.

**Order sensitivity.** For the first four contrasts, measure absolute change in the signed rotation gap after permuting scene order. The mean change was 0.00356° and 0.00355° in the two AdamW runs. The corresponding mean absolute gaps on those same four pairs were 0.00225° and 0.00460°. One of four scoring winners and two of four development winners flipped in each AdamW study. Under SGD, the order change averaged 0.000029° against a gap of 0.01566°. These are descriptive repeatability checks on four pairs.

**View-count confounding.** The unadapted model had higher rotation error on wide inputs in all 32 training scenes. Wide inputs improved aligned depth in 21 of 32. The combined camera changes made the two configurations distinguishable even before training. The design balanced total exposures across arms, but the number of wide inputs within each arm varied. Four initial pairs and only one fresh pair had equal wide counts. For fresh SGD, simply predicting the arm with more wide inputs got all seven non-tied rotation predictions right. That leaves only one matched-count contrast with which to distinguish more sophisticated rankings. These are post hoc diagnostics.

## Integrity and cost

| Slurm job | Outcome | One-B200 elapsed time |
| --- | --- | ---: |
| 28339 | Stopped when the first duplicate arm failed exact equality. Excluded from results. | 71 s |
| 28342 | Initial AdamW, completed | 53 s |
| 28347 | Fresh AdamW and SGD, completed | 55 s |

All three used def-jacobson. Together they occupied one B200 for 179 seconds (0.0497 GPU-hours by allocated wall time). The successful runs peaked at 7.42 GiB of PyTorch allocated memory, specific to the frozen-feature implementation. The first failure did not record error magnitude. Enabling deterministic PyTorch/cuDNN and setting the cuBLAS workspace before launch yielded zero measured duplicate-arm differences. The original cause was not isolated.

Both completed jobs passed strict loading, full-model versus cached projection comparisons, feature and gradient replay, post-update forward comparison, exact arm replay and checkpoint restoration. No checkpoint updates were persisted. The archive contains the raw JSON values with whitespace compacted, plus regenerable summaries. Healthy numerical checks cannot eliminate shared-data dependence or synthetic-domain limitations.

## Next experiment

Lock equal counts of narrow and wide views in every arm and mini-batch. Within each scene block, vary **which** scenes receive the wide tuple. Compare a fixed scene-independent geometry rule, gradient norm and query alignment under identical orders. Cross multiple training orders with independently generated scene pools, include a single-step optimizer-matched prediction, and quantify uncertainty at the scene-pool level. Test the rule on calibrated natural imagery before scaling. Proceed only if conditioning on queries improves held-out decisions beyond cheaper controls by a predeclared useful margin.
