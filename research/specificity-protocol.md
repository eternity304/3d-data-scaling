# Do proponents transfer across scenes or camera baselines?

Locked 26 December 2026 before scoring. The [previous comparison](benchmark-results.md) found high deletion ranking could coexist with poor targeted removal. A shared deletion effect, camera preference and scene-specific fit could each contribute.

## Feasibility

[Archived audit](specificity-audit.json) via omega_pilot.specificity.audit on research. No distinct triples matched both the training scene multiset and number of wide views within any method or within the random bank. The old archive retained only diagonal targeted outcomes. On 25 queries per baseline, drawing one of 100 observed random deletions independently per donor and comparing its own effect with the other 24 yields approximate 95% null ranges of ±0.033 narrow and ±0.22 wide in millionths of loss (10,000 draws, seed 18101). These are noise scales on the old bank, not a guarantee of power on selected deletions.

## Design

Keep the entire deletion fixed and change its recipient. Every proposed triple is replayed on every query, so training scene, camera counts, step positions and order are identical within a comparison. Any recipient-only response cancels in the balanced average. This estimates specificity of current choices, not the value of replacing one training view by another.

Retain [job 28370](regime-protocol.md) training tuples, model and loss from the [benchmark](benchmark-protocol.md). For validation use [job 28355](balanced-protocol.md) cached synthetic scenes 1000–1007, 1100–1107, 1200–1207, 1300–1307. Both camera baselines per scene, 32 independent scene units, 64 queries. These appeared in earlier balanced experiments, are new to TDA and disjoint from all current updates. They are development data. No final test images enter scoring.

Recompute all eleven methods including the full-batch ASTRA adaptation with 16 refinements, omitting the extra damping sensitivity from the previous comparison. Average signed scores over permutations 16100–16115. Freeze each query's three highest scores (ties by index) before evaluation. Replay the deduplicated union over 17200–17215, four epochs, 32 steps, AdamW at 1e-5, original denominator and zero weight for deletions. Do not replace identical choices or drop ties. Private caches and order-level scores remain in scratch. One CPU under def-jacobson capped at six minutes, no GPU.

## Endpoints

For each method, compute deletion loss minus intact loss for each donor and recipient. Positive means that removal hurts.

1. **Scene gain** subtracts the mean for all 31 other scenes at the same baseline from the donor's own effect. This isolates within-baseline specificity.
2. **Baseline gain** subtracts the effect on the other baseline of the same scene. This measures camera bundle specificity, including changed visibility and rotation.

Average over paired scenes and orders. Report both baseline strata for scene gain. Use separate two-sided 95% intervals from resampling evaluation orders and deleting one whole paired scene at a time (jackknife standard error with 1.96 multiplier, recompute recipients). For both endpoints use one-sided randomization tests for positive affinity. Permute paired scene identities jointly within baseline for scene gain and independently swap baseline labels within each scene for baseline gain. Use the same 10,000 draws for all methods (seed 18102), add one to numerator and denominator, and apply Holm correction across all 22 tests. Treat an effect as supported here only when adjusted p ≤ 0.05 and both interval lower bounds exceed zero. Inference conditions on the scoring ensemble and fixed training data. Report ties and concentration. No method selection or unseen benchmark claim.
