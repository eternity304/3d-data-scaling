# VGGT-Ω experiment plan

Draft for review • 25 December 2026 • No training results yet

## The decision we want to make

Should we spend scarce GPU hours scoring training views, or would a simple geometry sampler give the same benefit? The first decisive comparison is **the extra predictive value of attribution over cheap features, within the same training scenes**. Each later claim requires an additional experiment. A successful checkpoint pilot alone cannot demonstrate pretraining efficiency.

## Causal question

Consider a training scene with one anchor image and two possible sets of three additional views, A and B. Each set forms a four-view configuration. Replacing A with B changes the geometry, visible content and potentially supervision quality. A change in training gradients can then affect shared parameters and the predictions for a new scene. Three competing explanations are that the choice only changes valid pixel count, that it selects visually similar scenes, or that pre-existing checkpoint knowledge determines the outcome.

Let Y_k be the negative error for capability k on a scene-disjoint query. For a fixed initialization, update rule, step budget and distribution of the other scenes' assignments, our target is

    Δ_k = E[Y_k after training with B] − E[Y_k after training with A].

This is the effect of substituting a particular bundle of views. Identifying the effect of *parallax alone* additionally requires controlled rendering or a credible matched design. Geometry, appearance and visibility are entangled in natural video. Never label a change in viewpoint as a pure parallax intervention without measuring the other changes.

## Evidence ladder

| Stage | Prediction | Rival explanation and discriminating test | Decision if the prediction fails |
| --- | --- | --- | --- |
| E0 · Measurement | Two independent replays yield the same tuple, tensors, masks and losses within tolerance. | Random sampling, stale resume or a camera convention bug. Use analytic depth and relative poses, reorder frames and deliberately invert a transform. | Fix the measurement before interpreting any score. |
| E1 · Local response | The score ranks short continuation effects above random and simple geometry. | A high gradient merely signals more supervised pixels or loss. Match coverage and compare loss, norm and geometry predictors. | Inspect reduction, optimizer state and training horizon. Keep the simple sampler as a viable outcome. |
| E2 · Generalization of scores | Frozen scores predict unseen combinations after retraining. | The scores memorize query content, one initialization or nearby frames. Evaluate fresh masks, seeds and query scenes. | Restrict conclusions to local sensitivity. Do not allocate a scale-up run. |
| E3 · Mechanism | A controlled geometry change produces the predicted capability-specific response. | Supervision quality, appearance or between-source differences drive the result. Render matched cameras and use a texture-only control. | Report a bundle effect or a quality filter. Withdraw the geometry-specific explanation. |
| E4 · Selection | A locked policy improves held-out outcomes at equal exposure and meets a target with fewer unique inputs. | Repeated sampling, a different objective or scoring expense explains the apparent efficiency. Compare random and geometric selectors with matched budgets and account for discovery cost. | State which resource was saved, if any. Keep the cheaper policy if gains are indistinguishable. |
| E5 · Transfer | A rule learned on one source or scale improves another without retuning. | The rule selects a particular source, model or task. Change one axis at a time and retest. | Bound the claim to the validated setting. |

## E0 · Establish measurement integrity

1. Build a tiny scene with known intrinsics, constant z-depth, one invalid patch and known camera translations. For parallel cameras a horizontal baseline b at depth Z gives displacement magnitude f_x b / Z. Check sign using the declared camera order. With pure rotation, camera centers coincide. The translation angle is undefined and must be excluded with a count.
2. Include an occluding foreground surface to test depth-consistent co-visibility. Independently check the known visible region rather than validating a projection with its own inverse. Verify updates to intrinsics after cropping, and consistent scaling of camera centers and depth.
3. Replay a fixed tuple twice from its manifest. Compare frame order, augmentation, masks, loss components and gradients. Include negative tests for a wrong pose convention, all-invalid depth and accidental cross-split scene reuse.
4. Load the [416 reference checkpoint](https://github.com/facebookresearch/vggt-omega/blob/48b23c8ce72c9a8fcf987f0d7f43d8e4870759f6/reproduction.md) in a fresh output directory. Confirm expected parameter keys and trainable layers. Log image dimensions, memory, throughput, accepted optimizer steps and restore behavior. Profile a short run before proposing a larger budget.

## E1 · A small randomized pilot

**Proposed starting design, subject to data coverage and profiling.** Use 16 training scenes with one pair of alternative four-view configurations per scene. Keep each anchor fixed. Construct eight random binary assignment masks and their complements. In each arm, expose every scene once per pass, at identical resolution and frame count. Every configuration appears in eight of the sixteen arms. Randomize scene order once per seed, use that order across arms, and match augmentation randomness by step and view slot. Do not derive matching from a mutable global RNG.

Restart all arms from identical Ω weights and a documented optimizer initialization. Use separate run directories. Start with a single pass to verify signs, then set a longer horizon using a development-only stability pilot. Repeat at least four complementary pairs with another seed to estimate noise. This is a diagnostic sample, with eight independent mask pairs in the first round. It cannot support stable estimates for all 16 individual scene effects. Budget the confirmatory run separately.

**Prediction before intervention.** Compute tuple scores using a common reference trajectory and fixed development queries. For each complementary pair, sum the differences between selected and alternative scores. Compare that predicted contrast with the observed query improvement. For an independent deployment test, freeze the scoring rule and evaluate selected sets on an untouched test split. Query-conditioned attribution to a particular query and transfer to new queries are distinct endpoints.

**Controls.** Include shuffled assignments within scene, training loss, gradient norm, co-visibility, normalized baseline, triangulation angle, valid pixel fraction, the Ω sampler and a geometry-only predictor. Compare gradient dot product, cosine and an optimizer-aware update if available. A single-step gradient dot product is a local baseline. Use multiple checkpoints only when a common trajectory exists. Train any fitted comparator using only development interventions.

**Positive and negative checks.** For a toy SGD update with one tuple, verify that an infinitesimal finite difference agrees with the gradient prediction before testing AdamW. Repeat an identical arm to estimate numerical variation. Swap labels A and B and verify the signed contrast flips. Shuffle score labels and rerun the full evaluation. A persistent advantage after shuffling is a leakage warning.

## E2 · Confirmation and uncertainty

- Partition by physical scene, grouping overlapping reconstructions, near-duplicates and related sequences before sampling. Maintain disjoint training, scoring, development and locked test roles. Record any possible prior exposure of the released model. Unknown pretraining overlap limits interpretation even with a perfect local split.
- Primary readout is the scene-averaged relative rotation error in degrees for anchor-to-other pairs. Secondary readouts are translation-direction error for nondegenerate pairs and depth AbsRel under one predeclared scale convention per scene. Report pose AUC as a practical benchmark. Separate raw error, aligned error and training loss. Never choose the alignment after inspecting test scores.
- Report signed paired improvements and uncertainties in physical units. For mask pairs use sign agreement and rank correlation across independent contrasts. Do not count a complement twice or treat pixels as independent replicates. For a separate LDS evaluation, use fresh random equal-size subsets and the per-query procedure in the [review](literature-review.md).
- Compare the geometry-only score with geometry plus attribution on identical interventions. Use paired differences, resampling independent mask pairs and query scenes as clusters, preserving seed pairing. Report seed variation separately. With few masks, prefer an exact randomization check under the assignment design to asymptotic significance claims. Zero-variance ranks are undefined.
- Estimate pilot variance before fixing the number of masks, scenes and seeds. Simulate power under the actual paired design. Before confirmation, lock the minimum practically useful gain, acceptable depth degradation, uncertainty procedure, holdout IDs, horizon and a primary comparator selected on development data. Keep exploratory subgroup tests separate. Never choose thresholds from the final test.
- Advance if the confidence interval for incremental performance clears the predefined useful gain and the depth guardrail holds. If the upper bound falls below the target, rule out a practically useful gain for this setting. If the interval straddles the target, call it inconclusive and quantify the cost of resolving it.

## E3–E5 · From a local effect to a pretraining claim

1. Test one mechanism first. At fixed scene and texture, vary camera centers while matching overlap as closely as possible. At fixed cameras, vary texture. Measure visibility, baseline-to-depth ratio and triangulation angles jointly. Test the predeclared interaction between training parallax and evaluation parallax. A generic improvement across all strata supports a weaker explanation.
2. Lock a rule on development data. Compare full pool, random, source/semantic balance, Ω sampling, co-visibility sampling, geometry diversity, attribution alone and attribution plus diversity. Start at 50% retention, then 25% only if informative. Compare policies at fixed total images and pixels, then compare time to target with all scoring costs. For a parity claim use a predeclared noninferiority margin and confidence bound.
3. Repeat a decisive contrast with independent geometry training at a feasible scale and fixed image initialization. The Ω benchmark checkpoint already encodes geometry. Its continuation measures adaptation. A smaller Ω-style variant must be labeled as a proxy and tested for ranking transfer before any large run.
4. Change one axis per follow-up, first unseen source, then model size, then dynamic reconstruction or correspondence. Keep downstream inference and adaptation budgets identical. Preserve a negative result as a limit on transfer.

## Required records before launching the confirmatory study

Freeze a manifest with source revisions, scene group IDs, image checksums, ordered views, camera conventions, transforms, realized masks and exclusions. Record the upstream and local commits, model and optimizer initialization, seeds, compute budget, treatment assignment, primary endpoint, all planned comparisons and stop conditions. Save per-scene outcomes and costs. Report deviations and failed runs alongside completed runs.

## Design check · what can eight pairs tell us?

For the pilot's directional diagnostic, count one win per independent complementary mask pair if attribution predicts the observed direction of the pose change. Fix the checkpoint, query pool and scorer before drawing masks. Aggregate repeated seeds per pair before counting and predeclare a tolerance for ties. Report ties separately. The calculations below condition on independent, identically distributed non-tied comparisons, with a fair-coin null for sign agreement. Shared data and correlated training noise can invalidate that model. Do not extrapolate this conditional test to other datasets.

The [exact binomial calculation](../scripts/sign_power.py) uses a two-sided 5% test. For eight pairs, seven correct directions yield p = 0.0703, and only eight correct directions give significant positive agreement. A method that truly gets 75% right has only a 10.0% chance of rejection in this design. Thus a null pilot result on its own gives little reason to abandon the hypothesis.

| Independent non-tied pairs | Minimum wins for positive rejection | Power at 65% agreement | Power at 75% agreement |
| ---: | ---: | ---: | ---: |
| 8 | 8 | 3.2% | 10.0% |
| 16 | 13 | 13.4% | 40.5% |
| 24 | 18 | 21.1% | 60.7% |
| 32 | 23 | 26.9% | 73.7% |
| 40 | 27 | 44.1% | 89.7% |

Reproduce with `python3 scripts/sign_power.py`. These are hypothetical probabilities. They are neither model results nor a power analysis for the primary incremental comparison. A geometry sampler could achieve the same sign agreement. Use paired score differences, seed noise and pilot measurements to design that comparison separately. Forty pairs would require at least 80 continuation runs per seed. No such runs have been scheduled.
