# Can the small proxy memorize opposing motions?

Locked on 2026-12-26 after [the motion balance screen](balance-results.md). The proxy produced only 0.14° of rotation on average. Before testing another sampling rule, ask whether the model can represent a fixed, repeated batch and whether joint supervision prevents it from learning the cameras.

## Fixed comparisons

Use only this repository's synthetic renderer, with no third-party data, pretrained weights or final test scenes. One batch contains all 16 training clips. Layout 820000 moves horizontally and 820001 vertically. Cross a baseline of 0.16 or 0.72 with both travel signs and both world turn signs at 0.145 radians per path step. Use the native step order (0, −1, 0.55, 1.25). The same anchor appears in all eight clips per layout. Fix the focal length to 64 px, use 64 px square uint8 images divided by 255, sample depth at patch centers and divide translation and depth by six. Every support turn exceeds the 2° tolerance.

Cross widths 64 and 128 with the original joint objective and a camera-only objective. Keep both original camera terms at 10 times their respective MSEs. Remove point, log-depth and log-focal losses together in camera-only runs. Hold four heads, four attention pairs, FP32, AdamW, gradient clipping and [learning rate schedule](pretrain-protocol.md) fixed. Each arm uses 1,000 full-batch updates (4,096,000 patch tokens). Match initialization within width by seeds 83001 and 83002, reverse arm order on the second seed. This matches tokens and steps. Wider runs cost more per step. No early stopping or selection.

## Decision rule

Score joint recovery per support at ≤2° angular rotation error and ≤15° translation-direction error, counting zero translations as failures. At update 1,000 require ≥95% on the training bank (at least 46/48) in each seed and lower mean rotation error than stationary and cyclically shuffled supports in each seed. Report direction and rotation separately, angular errors, predicted turn, opposing and reinforcing subsets and training trajectories at 0, 100, 500, 900 and 1,000. Compare supervision within width and width within objective. A pass establishes feasibility on this bank only. A failure is specific to this optimizer, budget and data.

Final controls use unchanged training labels with supports reordered to 2,3,1 or cross-view attention disabled at inference. The latter also changes internal activations. Transfer probes repeat the same grid with new surface textures (seeds 822000–822001) and on 16 new layouts 821000–821015 with alternating axes. These are descriptive checks for dependence on appearance. Two training seeds and two training layouts cannot support population claims. Even a memorization pass needs convincing transfer before camera attribution. No automatic expansion.

## Execution

One def-lindell Trillium debug H100 job with an eight-minute ceiling. Estimate 0.04–0.08 GPU-hours from job 1656048. Use scripts/fit.sbatch from a clean clone with absolute project path and locked revision arguments. Put all outputs in Trillium scratch, including input banks, final optimizer states and checkpoints. Archive compact camera predictions, labels, environment and checksums in Git.
