# Prospective comparison of camera baselines for scoring

Locked before extracting new measurements. Earlier [cross-over observations](balanced-results.md) suggested that wide views may provide useful scoring gradients even when deployment cameras are close. The narrow-scene result changed sign across earlier splits. The purpose of this study is to decide whether to customize scoring views for each evaluation regime.

## Fixed design

Eight disjoint synthetic pools, IDs 10–17, with scene seeds 10000 + 100 × pool + index. Each pool has 16 training scenes, eight scoring scenes and eight evaluation scenes, in that order. Render each scene twice with the same anchor, intrinsics, texture and supporting frame order under the existing 0.10 and 0.65 m baseline multipliers. These bundle changes in translation, rotation and visibility. No scene changes roles. No previous pilot inputs are included.

Reuse the [balanced protocol](balanced-protocol.md) with 24 complementary pairs per pool, four balanced batches of four, two batch orders and fresh mask seeds 7300 + pool. Only the final quaternion projection is updated, using four AdamW steps at 0.00001 with zero weight decay. The checkpoint is VGGT-Ω 416. Forecast initial training gradients through the optimizer and project the predicted parameter decrease onto the gradient of mean relative rotation angle. Keep predictions separate from the evaluation outcomes.

**Policies.** Narrow, wide and mixed use precisely one four-view observation of each scoring scene. Mixed alternates wide and narrow by parity of pool plus scoring index. Match uses the corresponding narrow or wide score as a function of the evaluation regime. This assumes regime labels are known, which favors matching. The training-only control projects the same predicted parameter change onto mean rotation-error gradients across all 32 candidate training configurations, common to both arms. It uses no external scoring scenes and preserves the batch-order signal. A random choice costs half the absolute arm gap in expectation.

## Decision and inference

Record the excess error of the selected arm over the better arm for every pair in degrees. Evaluate both regimes on the same eight scenes. Take means over 24 pairs, two orders and two evaluation regimes with equal weights. Predicted ties receive half gap. Retain continuous costs for small gaps. Use the previous 0.000001° tie tolerance for directional accuracy only.

**Primary contrast** is mean excess error under always-wide minus mean excess error under matching. Positive favors matching. Because the policies coincide for wide evaluation, the difference equals half the corresponding narrow-evaluation contrast. Count the eight pools as the independent observations. Use a two-sided exact sign test at 5% across nonzero pool differences, and show pool-level effects, a leave-one-pool-out range and a descriptive 95% percentile bootstrap interval for the mean (20,000 whole-pool resamples, seed 73001). Require agreement in direction of the mean and sign test, and a mean absolute policy difference of at least 0.0001° for a directional recommendation. This exploratory screening threshold is roughly a tenth of the previous random-choice loss. It does not imply practical utility in applications. Otherwise leave the policy choice unresolved.

**Secondary contrasts** are the effect of using the opposite scoring baseline instead of matching under each evaluation condition and their sum (interaction). Positive interaction alone does not establish that matching beats always-wide. Report mixed and training-only controls, random choice, and the sensitivity of recommendations to order. Do not promote a post hoc winner to the primary claim. Restrict conclusions to this synthetic generator and four-step local adaptation.

## Compute

One short def-jacobson B200 allocation, five-minute ceiling. Expect about 0.03–0.06 GPU-hours with three rendering workers and no visibility computations. Save features privately in scratch and do the 768 adaptation runs on CPU. Before the new run, the scoring implementation reproduced 384 previous forecasts exactly using archived features.
