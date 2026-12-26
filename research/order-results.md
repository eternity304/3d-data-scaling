# Why changing training order changes the ranking

26 December 2026 · [Fixed-panel plan](order-protocol.md) · [Context diagnostics](order-followup.md) · [Controlled interventions](order-intervention.md) · [Replay instructions](order-replay.md)

**Finding.** In this short VGGT-Ω adaptation, an example's neighbors in its first batch strongly affect the consequence of removing it. Removing examples changes both the gradient and the scale AdamW uses to update each parameter. The early and later contributions often oppose each other. Their small net effect can change rank when the first batches change.

**Decision.** Keep the single-trajectory attribution method for explaining a specified run. The [original test](tda-results.md) of transfer to other training orders still failed. Do not deploy this ranking for selection. The diagnostic controls below do not establish a better training recipe.

## 1. Start with the measured effects

[MAGIC](https://arxiv.org/abs/2504.16430) distinguishes the effect of changing an already specified training run from an effect averaged over training randomness. Following [Bergson's cross-seed procedure](https://github.com/EleutherAI/bergson/tree/main/examples/gpt2_wikitext_leaderboard), we kept the scoring run (order 42) separate. The five other orders shared 100 random removal sets of three training tuples and 50 scene-disjoint queries. The original score matrix was held fixed. Changing the order changed the actual losses that the scores were trying to predict.

| Measured effects on the same removal sets | Mean per-query Spearman agreement |
| --- | ---: |
| VGGT-Ω, all ten pairs among orders 43–47 | 0.085 |
| VGGT-Ω, disjoint pairs of two-order means | 0.112 |
| Public GPT-2 bank, one pair of seeds | 0.881 |

The GPT-2 reference also changes dropout and uses a different task, model and data scale. It is a check on the analysis. It cannot identify which difference between systems causes the gap. The fifteen comparisons of two-order means share orders. They range from −0.044 to 0.335.

**Signal audit.** [Vary et al.](https://arxiv.org/abs/2611.19451) motivate estimating training noise separately from subset differences. Here all subsets on a given run share a schedule. We centered the removal effects over subsets within each order and query. This removes any common shift that cannot affect ranking. For independent whole orders, the average inner product between different centered vectors estimates the squared magnitude of the expected vector on this fixed panel. The ratio to mean single-order squared magnitude was 0.004, ranging from −0.028 to 0.050 when omitting one schedule. Nine of 50 per-query estimates were nonpositive. The data cannot precisely resolve the stable fraction. Do not turn this estimate into a corrected Spearman score, a hard reliability ceiling or a required number of runs. See the [panel statistics](order-28394/panel.json).

## 2. Locate the order dependence without training

**Batch context matters.** The [AdamW analysis of Deng et al.](https://arxiv.org/abs/2605.18814) motivates tracking both the first moment of the gradient and the second moment of its coordinates. Write the batch gradient as g, the two bias-corrected averages as m and v, and the update direction as m / (√v + ε). An example changes m directly. Its influence on v also depends on the gradient of the other examples in its batch, because the derivative of g² is 2g times the perturbation. Shuffling changes that multiplier even if the example gradient stays fixed.

We computed the tuple gradients once at the original checkpoint from the archived features. For each exposure we differentiated the sum of the 32 AdamW updates while holding those gradients fixed, then projected the response onto each query gradient. We did not fit a scale or train a predictor. This uses the actual schedule as input and cannot be interpreted as a cross-order prediction from order 42.

| Information supplied to the calculation | Agreement with measured losses, mean LDS |
| --- | ---: |
| Actual schedule and both moment derivatives | 0.693 |
| Actual positions, optimizer response averaged over the four other orders | 0.301 |
| Actual response averaged over all positions | 0.186 |
| Actual adaptive scales, suppress their derivative | 0.143 |
| Another order's complete forecast | 0.193 |

The matched calculation beat timing alone in all five orders. It recovered **76.6% of order-dependent variation** but only 6.0% of variation after removing common shifts alone. It explains changes across schedules much better than the absolute size of each removal effect. The order-dependent recovery ranged from 70.0% to 80.1% when leaving out one order. [Calculation results](order-28394/diagnostic.json).

**Exploratory localization.** Restoring only the immediate batch gradient to the other schedules' derivative calculations retained 0.683 LDS. Keeping only the other steps retained 0.384. Approximating the immediate batch by its count of narrow and wide tuples and their group-mean gradients gave 0.597. Keeping only its projection along the mean training gradient gave 0.688. These [hybrid calculations](order-28394/context.json) modify derivative inputs and do not correspond to realizable training schedules.

**Direct check in the archive.** For each removed wide tuple, count the other wide tuples left in its batch after deletion, then sum these counts within its removal set. After subtracting schedule and removal-set means, the correlation with the change in query-mean loss was −0.568 in epoch one. The other epochs gave −0.116, −0.142 and −0.057. All 50 queries had a negative first-epoch association. Among 120 permutations of the five whole schedule labels, the real alignment had the largest absolute correlation. This was exploratory, and the queries are dependent. Wide counts are a proxy for batch composition. Camera geometry alone has not been isolated. [Exposure checks](order-28394/exposure.json).

## 3. Test the mechanism with finite removals

We replayed the same five schedules from the same initialization. The full-removal control matched every archived query loss change within 1.5 × 10⁻¹⁷. Then we changed only the exposure window or the response of AdamW's denominator. All 32 steps and all 50 evaluation queries remained fixed.

| Removal schedule | Rank agreement between orders | Recovery of the full order-dependent variation |
| --- | ---: | ---: |
| All four epochs | 0.085 | 100% by definition |
| Epoch one only | 0.393 | 86.0% |
| Epochs two through four only | 0.828 | 13.5% |
| All epochs, denominator fixed to the intact run | 0.964 | −106.9% |

For each query, subtract both the order mean and the removal-set mean and add back the grand mean. This leaves the part of the effect that depends jointly on order and the particular removal. Recovery is one minus the squared discrepancy from that full-removal component divided by its squared magnitude. Negative values indicate worse reconstruction than predicting zero. Rank stability and recovery answer different questions. A control can produce consistent rankings precisely because it removes the mechanism that made the original run unstable.

**Timing passed the planned check.** Early-only recovery ranged from 82.0% to 87.4% across the five leave-one-order-out checks, exceeding later-only recovery each time. Adding the two exposure windows reconstructed 99.99% of the full order-dependent variation. The two windows' order-averaged, centered effects had cosine −0.835. Opposing early and late effects weaken the common ranking.

**Scaling passed the planned check.** We fixed each coordinate's denominator at each step to its value from the same order's intact run. Gradients, first moments and weights still responded to deletion. The squared difference from ordinary removal was 2.07 times the full order-dependent variation (1.76–2.28 when dropping one order). This ratio includes cancellation and cannot be read as a percentage caused by scaling. The fixed-denominator control had a much stronger common signal. Its order-mean centered effect had RMS 6.45 × 10⁻⁶, compared with 0.71 × 10⁻⁶ for ordinary removal. The full order-dependent residual had RMS 1.41 × 10⁻⁶. See [finite effects](order-28394/effects.json).

![Early and late effects often oppose each other. The adaptive response largely offsets the effect with scaling held fixed.](order-28394/cancellation.svg)

The right panel defines the scaling response by subtraction. Its alignment with the dashed line visualizes cancellation. The controlled intervention supplies the evidence for the scaling mechanism. The plot does not independently establish it.

## Scope and next decision

This is a controlled result for four epochs of last-layer rotation adaptation on synthetic scenes, with AdamW moments initialized at zero and removed observations zero-weighted in place. It does not establish that early training dominates a long pretraining run or that freezing AdamW scales improves accuracy. The same development data motivated the diagnostic and supplied the interventions.

For a portable selector, the next step is to estimate the order-averaged target with scoring schedules independent of evaluation schedules. Compare a multi-order attribution estimate with gradient cosine and a query-shuffled control on held-out removal sets. Predefine the budget and a failure condition before computing scores. Keep this separate from an explanation of the original run. No GPU scale-up is supported.
