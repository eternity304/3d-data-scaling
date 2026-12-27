# Frozen VGGT-Ω reference for multiview reconstruction

Locked 26 December 2026 before scoring. The [proxy screen](support-results.md) failed across seeds. Does a released model show a clear benefit from three distinct views on those same development scenes? A positive result would justify using this task to screen a stronger proxy. A negative result calls for auditing the task and controls first. Neither outcome qualifies a model for [v1](transfer-protocol.md).

## Paired design

Use the [pinned release](omega-diagnostic.md), upstream 48b23c8ce72c9a8fcf987f0d7f43d8e4870759f6 and vggt_omega_1b_416_reproduce.pt (SHA-256 e900833330eb0e570e10543e6108d0dd704fa7c8dbc32738a645987875298896). Frozen eval with default autocast, seed 530, batch four. No fitting of model parameters. Use all [six conditions](support-protocol.md) in order on the same 16 layouts 880000–880015 and 16 motions per layout. No reserved scenes. Reuse the one identical repeated-anchor clip per layout. Verify fixed anchors, common poses and focal ratio one. Keep the panel digest and file hashes.

Primary input is a fresh native 416 px render of each scene with RGB rounded to uint8. Secondary input is the proxy's original 64 px RGB scaled to [0,1] then bilinearly resized to 416 with align_corners=False. Rerendering can change aliasing and texture sampling. This is an input sensitivity check. Recompute all 20 frozen proxies on original inputs, requiring agreement within 1e-6 with each previously archived unaligned point error.

## Shared score and decision

Sample predicted anchor optical-axis depth bilinearly on the original 64 target rays at pixel centers (4.5 + 8i)/64 on each axis for i from 0 to 7. Backproject in anchor coordinates using predicted focal ratios and centered principal point. Target depths use the original division by six. Per clip and condition fit one positive scalar s = sum(P · T) / sum(P · P) over points, using prediction P and target T. Report mean Euclidean distance from sP to T. This target-assisted diagnostic removes global scale. It cannot assess metric scale. No rotation, translation or per-point fit. Also report sensitivity using the true focal ratio and refitting s.

Average motions within layout, then layouts equally. For native VGGT-Ω require at least 5% reduction in mean error versus repeated anchor, positive gain versus cyclic scene mismatch and versus repeated first support, plus strictly positive lower paired 95% percentile limits for absolute error reductions versus repeated anchor and first support. Resample whole layouts 5,000 times with NumPy default_rng(880501), paired across conditions. Relative gain is 100 × (control − intact) / control using means. Report repeats of second and third supports descriptively. Apply the same summary to resized inputs and proxy families, checking each seed for mean thresholds and averaging seeds before layout resampling. Only the native reference decides the question. Intervals condition on trained states. Retain the prior unaligned proxy decision.

## Resources

One CPU core each for preparation and replay. One def-jacobson B200 inference job on Tidewater estimated at 0.03–0.06 GPU-hours with a five-minute limit. Keep all weights and renders in scratch. No training, adaptation or attribution runs.
