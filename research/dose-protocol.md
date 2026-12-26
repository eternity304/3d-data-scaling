# Stage 3A | Does a smaller update preserve real camera accuracy?

26 December 2026. Set before computing intermediate results. The [previous experiment](eth3d-results.md) established the endpoints. Reuse those same 46 policies and 16 orders. No new benchmark scenes or GPU work.

## Question

The released head may already be well adapted to real cameras. The [authors' report](https://github.com/facebookresearch/vggt-omega/blob/main/reproduction.md) describes accelerated training, initialization and changes of sequence length. It does not certify a stationary point of the pretraining objective. We lack the original optimizer state and training stream. The replay starts fresh AdamW moments on a synthetic rotation objective. It can test local sensitivity of this checkpoint. It cannot estimate the value of examples during large-scale pretraining.

A positive derivative of real rotation error along a synthetic update means that sufficiently small movement in this direction increases that error. If the derivative is negative but finite steps hurt, investigate overshooting. Mixed signs suggest scene dependence. Test both the realized final displacement and the actual first step. Compare with negative full-batch training gradients for each fixed selection to separate objective direction from minibatch Adam dynamics. No real gradient enters a training update.

## Prespecified replay

- Use the original [selection policy file](eth3d-28417/policies.json) and [camera audit](eth3d-28417/audit.json). Labels, inputs and deduplication are unchanged. Real data stays evaluation-only. Add eight [previously cached SLAM windows](motion-protocol.md) from job 28374 as one four-view real control. This clip partially controls for frame count and cannot isolate the effect of domain.
- Use all-pair relative rotation error in degrees with atan2 and orthogonalized DSLR targets following the [identity check](eth3d-protocol.md). Average scenes equally. Keep the four-view SLAM clip separate. Use double precision and evaluate against the replayed initialization so the zero point is identical. Check the earlier DSLR sensitivity metric at both ends within 1e-8 degrees. This is a diagnostic distinct from the official pose AUC.
- Evaluate the line from initial to fitted weights at fractions −1, −0.1, −0.01, 0, 0.001, 0.01, 0.05, 0.1, 0.25, 0.5, 1. Negative fractions test reversal. Check directional derivatives with autograd and central differences. Include a Gaussian direction of the same parameter norm per head (seed 19300) and final directions rescaled to the common median length. Compare at 1% and 100%. Matching Euclidean parameter length does not imply identical output drift.
- Replay actual AdamW steps 1, 2, 4, 8, 16, 32 at 1e−5 and 1e−7. Match prior standard-rate endpoints within 1e−12 absolute and 1e−10 relative tolerance. Record path norms. Check whether a reduction in learning rate changes the sign of the effect. No rate sweep or selection on these references.
- The primary comparison is the balanced random policy average (32 choices across 16 orders), so that arbitrary attribution choices cannot drive the diagnosis. Describe all methods and per-scene signs. Orders and policies share data. Counts of sign agreement are descriptive. Look for joint improvement on synthetic development and all three real references before considering smaller adaptation a promising remedy. A loss on one clip does not settle generalization. No deployment or new method ranking from these observations.

One CPU under def-jacobson, four minutes maximum. Keep raw private tensors in scratch. Archive only errors, norms, directional statistics, provenance and checks.
