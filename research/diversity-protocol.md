# Equal-budget training diversity

25 December 2026. Motivated by the [reverse-training diagnostic](reciprocal-protocol.md) in which five of six pools showed larger selection gaps off the training path in both directions. On prior arms, single-path training improved the mean on both evaluation paths relative to frozen, with a larger improvement on the training path. Lock this comparison before running any mixed training.

## Treatments and pairing

Use cached +x and redirected observations from jobs 28370 and 28374, pools 12–17. Draw 24 fresh complementary baseline pairs per pool, excluding the earlier 24 and 48 pairs, in canonical balanced-mask enumeration with Python Random seeded by 91400 + pool. For each pair, in each group of four training scenes randomly draw one narrow and one wide member for +x, assigning the other two to the redirected direction. Use that same direction vector for both baseline assignments and also evaluate its complement. A baseline flip exchanges narrow and wide within each direction. No reused development scene changes roles.

Hold the 16 training scenes, one four-frame tuple per scene, wide count per batch, four AdamW steps, model and quaternion projection fixed. Use each baseline assignment with the original and reversed order of four batches. Compare pure +x, pure redirected, mixed within every batch and mixed in two contiguous blocks. For blocked training, stably group the same selected rows by path, keeping two of each baseline per batch. Average both possible path orders, so first-path priority cannot give one direction an advantage. The within-batch versus blocked contrast keeps the exact same observations. It includes the effects of regrouping scenes and optimizer order.

## Outcomes

Evaluate the same eight held-out scenes at both baselines and both paths. Use float64 CPU replay and average the two path means equally. Check pre-update rotation errors and report mean reductions. The primary contrast is the mean of both pure-path errors minus within-batch mixed error. This compares mixing inside training with a fair coin over single-path training. Secondary contrasts are blocked minus within-batch error and the better pure path's mean error minus within-batch error (choose the pure path per pool after averaging assignments and orders). Higher is better for mixing. Also report each path separately, both opposite-direction pools and four perpendicular pools.

Screen for new independent verification if primary improvement exceeds 0.001° in the mean and is positive in five or more pools, with positive mean against the better pure policy. This is ten times the previous small assignment screen because changing the training recipe needs stronger evidence. Avoid a blanket recommendation if either direction group has negative mean effect. Call batch placement consequential only if its absolute effect exceeds 0.001° with consistent sign in five pools. Treat pools as developmental units. No claims about full pretraining, independent imagery or depth. No new GPU work.

## Implementation checks

Store assignment IDs, condition, order and endpoint means per arm. Confirm that every mixed arm contains exactly the same observations as both blocked schedules, and every batch is balanced. Compare the two pure conditions with the earlier interventions at the level of direction and scale. Independently reconstruct the summary and check that the balanced masks, weights and scene identities agree.
