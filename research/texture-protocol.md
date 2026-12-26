# Does training texture diversity improve camera transfer?

Locked 26 December 2026 following the [memorization check](fit-results.md). The proxy fit every camera but failed with replacement surface textures. Test whether varying those textures forces transferable motion learning. An alternative is that appearance variation reduces overfitting by suppressing motion estimates. Distinguish these with the stationary reference, prediction magnitudes and signed reversal responses.

## Intervention

Use the repository's synthetic renderer only. No external assets, weights or test scenes. For each layout cross horizontal and vertical motion with the eight [memorization motions](fit-protocol.md). Keep the same four views, support order, focal ratio 1, 64 px uint8 images divided by 255, depth sampled at 8 px patch centers, and translation and depth divided by six. Each update contains the full 16-clip grid from one layout and one surface realization.

Use layouts 840000–840003 for 250 epochs of four updates, each epoch a new random order. For each layout draw a permutation of its ten training texture IDs every ten epochs, from NumPy default_rng seeded by the initialization seed plus 10000 after sampling layout orders. For layout index i use texture seeds 842000 + 10i through 842009 + 10i. The fixed policy repeats its first draw for all 250 visits. The diverse policy uses each draw 25 times. Thus the first epoch, geometry at every update, number of images and support labels match within each seed. Repeated exposure to a particular image necessarily differs. Both arms have access to the same initial four textures.

Use the original width-64 SmallGeometry, joint loss, FP32, AdamW and [learning rate schedule](pretrain-protocol.md), 1,000 steps and 4,096,000 patch tokens per run. Pair initialization and schedules for seeds 85001–85004 and alternate policy execution order. Save predictions on the four shared training blocks at steps 0, 100, 500, 900 and 1,000. Save final weights, optimizer and held-out predictions. No checkpoint selection.

## Evaluation and decision

Fresh surfaces use four unseen textures on each training layout (843000 + 4i through 843003 + 4i). Independent layouts 841000–841015 each receive one new texture (844000–844015). Both panels contain 256 clips and 768 support pairs each. Keep paired observations together. The primary effect is diverse minus fixed joint success at step 1,000 on fresh surfaces. Report all four paired differences and the corresponding independent-layout comparison. Joint success requires rotation error ≤2° and translation-direction error ≤15°, undefined directions fail. Also report components, rotation error, predicted turn magnitude and the [matched reversal projections](fit-results.md) separately for world turn and travel. A cyclic support permutation (2,3,1) keeps labels fixed.

Call a panel a pass only if joint successes increase in every paired seed and each diverse run both beats the stationary and shuffled mean rotation errors and has positive mean gain on both reversals. Require both panels for advancement. Check component outcomes for tradeoffs. Scores on the shared training blocks indicate memorization only. This is a small screen conditional on four training layouts, not evidence of attribution fidelity. No camera TDA, additional training or automatic scale-up from this job.

## Resources

Run scripts/texture.sbatch on one Trillium debug H100 under def-lindell. Estimate 0.04–0.08 GPU-hours from job 1656254 with an eight-minute ceiling. Store all outputs in Trillium scratch and archive compact labels, schedules, predictions, environment and checksums in Git. Check the paired schedule and renderer on CPU before requesting compute.
