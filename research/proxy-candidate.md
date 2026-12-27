# A candidate for the next attribution study

27 December 2026. Design proposal only. The [review](https://chatgpt.com/share/6b30a7f9-360c-83ea-982b-17f5b877bf8d?ogimg=plain) suggests limiting the time spent developing proxies. The next model must be affordable to retrain, perform well on unseen layouts and exploit additional views. A model can fail any one of those requirements even if it satisfies the others.

## One candidate and a stopping rule

- Start from the [existing alternating attention blocks](../omega_pilot/pretrain_model.py). Test width 256, eight heads, four block pairs, 128 px RGB and 8 px patches. This would give 6,437,128 parameters with the existing heads and no extra learned matching projection. The count is 96d² + 569d + 8 at width d. Each four-frame clip has 1,024 patch tokens versus 256 previously. At unchanged batch and step count the patch-token budget quadruples. The larger width raises compute further. The minimum viable model size remains unknown.
- Reuse the 2,000 [motion-balance layouts](balance-protocol.md) and both motions with the existing random schedule. Rerender natively. Keep reconstruction supervision. Add a correspondence loss on normalized patch features using the exact projection of each visible anchor center into support images. Mask occluded and off-image points. Test the labels against the renderer first. Never provide ground-truth cameras at inference.
- For the first engineering check on Trillium, measure peak memory, examples per second and checkpoint size at a fixed global batch. Use the measured cost of one forward and backward update to estimate a two-seed screen, independent restarts and interventions before scheduling them. Keep GPUs off Tidewater for this training. No budget has been committed.
- Before a two-seed screen, register disjoint development layouts, matching loss weight, optimizer schedule and absolute-error criterion. Use the constant-depth plane, repeated anchor, repeated genuine support and mismatched supports. Require lower intact error than the calibrated plane, consistent gains over controls across seeds, and held-out correspondence accuracy above an image-only matcher. Check new layouts and changed textures. Record both component errors and the [paired targets](paired-utility.md).
- If the single candidate fails, stop tuning this family. Assess an established multiview stereo model with an explicit camera-input contract. A calibrated model answers a different question about conditional depth recovery.

## Cost and validity checks

The next CPU task is to test visibility and label generation for this resolution, including occlusion boundaries and half-pixel conventions. A successful lookup using true geometry only verifies labels. Any claim about learned matching requires predictions from the trained model.

A 128 px model changes the [v1](transfer-protocol.md) input specification. Write a new registration with fresh scene IDs before validation. Keep the v1 bank sealed. The first attribution result should compare predicted replacement effects with independently measured changes on held-out layouts, using gradient cosine and a geometry baseline, with scoring and evaluation schedules independent. Neither a good reconstruction score nor passing the support screen validates attribution.
