# Why does the original path dominate mixed choices?

25 December 2026. A follow-up prompted by the [mixed-motion experiment](mixture-protocol.md). Lock the reverse-training comparison before reading those outcomes. All results are developmental. Use only the existing caches and one CPU thread.

## Question and falsifiers

On redirected training, original-only scoring cost 0.000190° and redirected-only scoring 0.002024° over the interior grid. A quarter-point weight error also cost more than equal scoring. Two explanations predict different outcomes.

- If +x intrinsically dominates, larger absolute arm gaps for +x evaluation should persist when training on +x.
- If the off-training path is more sensitive to these mask choices, the larger gap should move to redirected evaluation when training on +x. This could depend on the angle between trajectories.

Keep all 48 fresh complementary pairs, both orders, same partner scoring scenes and both evaluation paths fixed. Reverse only the training path. Compare mean absolute pair gaps at the two endpoints. For each training path, divide the off-path gap by the on-path gap after averaging pairs and orders. Flag reversal if both ratios exceed one in at least five pools. Report the three reciprocal groups separately. Use the grid, metrics and policies from the [mixture protocol](mixture-protocol.md) for the reversed experiment. Report geometry baselines on the actual training path.

## Additional controls

Check whether the extra value comes from using external scenes or access to alternate camera observations. Compare the partner rule with a scorer built from both paths on the training scenes themselves, using the same gradient formula. The latter requires 32 additional tuples beyond the training candidates, whereas the external partner uses 64. Report both training paths. Keep evaluation scenes isolated.

For the same exposure count, compare equal or correctly weighted partner gradients using eight scenes against both-path training gradients using eight scenes. Use the first eight scene IDs in each pool, both baselines, neither optimized nor sampled. Average over grid, pools and orders. Report both costs and the difference. These are secondary diagnostics. No tuning on this split, no new GPU job.
