# Stage 2 · Diagnosing order sensitivity

26 December 2026. Lock this analysis before computing the decomposition. We already know the [six order results](tda-results.md). These are explanatory tests on an existing development bank, with no extra training, fresh order draws or model selection. The [previous transfer decision](tda-repeat.md) stands.

## References and target

The [MAGIC paper](https://arxiv.org/abs/2504.16430) distinguishes one realized training procedure from prediction across randomness. Follow [Bergson's cross-seed comparison](https://github.com/EleutherAI/bergson/tree/main/examples/gpt2_wikitext_leaderboard) with the same removal sets. Use [Vary et al.](https://arxiv.org/abs/2611.19451) to separate variability of effects from uncertainty in estimating them. [Deng et al.](https://arxiv.org/abs/2605.18814) motivate tracing both AdamW moments.

The scores in the published local bank come from order 42. Use orders 43–47 for transfer. Retain 42 only for implementation checks and for comparison to the previously observed same-order success. Treat all 100 subsets as a fixed panel, including overlaps. The observations are query loss differences after removal relative to intact training in that order. The target for future training is the average effect over orders at fixed initialization. The local experiment only changes permutations. The public GPT-2 comparison also changes dropout.

## 1. Is the signal in the outcomes repeatable?

For each query separately, center the 100 removal effects **within each order**. Call the result z. Use mean squared length V (averaged over orders and subsets) and mean cross-product S of distinct orders (averaged over all unordered order pairs and subsets). Under independent draws of whole schedules, S estimates the squared length of the order-expected centered effect. V − S estimates the order-dependent variance. The expected mean-squared error of an average of R independent centered schedules is (V − S)/R. Pool squared quantities across queries before taking ratios. Also show per-query median ratios, nonpositive counts, drop-one-order sensitivity and ranks of disjoint two-order averages. Report the separate contribution of common shifts across all subsets, which disappear under ranking.

This adapts a variance argument to dependence across subsets under a common schedule. It does not adjust Spearman LDS by dividing by an estimated correlation ceiling. Keep negative estimates visible. There are only five held-out schedules. No inference treating the 100 × 50 cells or order pairs as independent. Compare the descriptive decomposition on EleutherAI's two public banks. Do not extrapolate a sample-size target from either bank.

## 2. Where does the variation arise?

Use archived checkpoint features from job 28370 and the exact permutations, deletion sets and targets from jobs 28378 and 28380. Compute training and query chord gradients only once at the initial projection. Do not fit any parameters. Calculate how each example weight would affect the sum of AdamW updates if those gradients stayed fixed. Project the result onto each initial query gradient. Compare with measured effects, conditional on the known schedule. This uses additional schedule information unavailable to the original fixed scorer. It tests a mechanism and cannot pass the transfer screen.

For each held-out schedule compare:

- Timing only. Keep the tuple positions but replace the optimizer response at every step by the response from each of the four other held-out schedules. Average the four forecasts before ranking.
- Matched schedule. Use the actual batch gradients with both moment derivatives.
- Fixed denominator derivative. Use the true per-step adaptive scales but suppress their derivative. This isolates what differentiating the second moment contributes.
- No position information. Average the matched response over steps before assigning it to tuples. All tuples appear four times.
- Negative control. Use another order's entire forecast including its positions, cycling 43→44→45→46→47→43.

Primary metric is per-query rank agreement averaged over queries and schedules. Also measure agreement after subtracting both query-specific order offsets and each subset's cross-order mean, and the fraction of squared residual variation reconstructed without fitting a scale. Show all five orders. Require a matched advantage over timing alone on at least four of five schedules and positive reconstruction of the order-dependent component before interpreting batch context. Check the analytical decomposition against automatic differentiation on a small fixture. Report epoch contributions descriptively. Do not infer that changing the optimizer or batching would improve a future training run.

## 3. Decision

If measured effects are unstable and a schedule-aware calculation explains the changing effects, treat this as evidence for trajectory dependence in this setup. Otherwise keep model dynamics, numerical issues or a poor local approximation in contention. The next action must address the identified source of uncertainty. No GPU scaling or selection claims.
