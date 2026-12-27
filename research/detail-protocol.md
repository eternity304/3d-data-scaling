# Does removing image detail change the value of additional views?

Locked 27 December 2026 before scoring. The [first reference](reference-results.md) separately rendered 416 px and 64 px inputs. Here the only intervention on the input is an antialiased resize round trip applied to every frame of the same native render. This measures the combined effect of filtering, resampling and altered input statistics. It cannot distinguish information loss, distribution shift and model limitations.

## Fixed design

Use fresh development layouts 881000–881015. Retain the [six support conditions](support-protocol.md), motion grid, frozen VGGT-Ω reproduction checkpoint, upstream revision, batch of four, seed 530 and [shared point metric](reference-protocol.md). Each layout has one fixed anchor and 16 motions. The RGB source for both arms is the same 416 px uint8 bank. Native input divides by 255. For the degraded input apply CPU torch float32 bilinear interpolation with antialias=True and align_corners=False to 64 px, preserve fractional intensity, divide by 255 and bilinearly enlarge to 416 with align_corners=False. Use the original 64-ray ground truth and verify poses. No RGB from the label renderer enters either input.

For each clip backproject predicted anchor depths with predicted intrinsics, fit one positive least-squares scale to the target and measure mean Euclidean distance in units of scene depth divided by six. Repeat with the true focal ratios at scoring time and refit the scale. Include a constant-depth plane with known calibration and the same scale fit.

## Primary contrast

For each layout average all motions. Define gain G = repeated-anchor error − intact error. The primary effect is native G − degraded G with predicted intrinsics. A positive result requires the lower paired 95% percentile limit above zero. Use 5,000 whole-layout bootstrap draws from NumPy default_rng(881501), shared across every contrast. Report both component errors and the degraded minus native changes. A gap that grows solely due to worse repeated-anchor error is insufficient evidence of better multiview reconstruction. Count layout wins and report the full uncertainty interval even on failure.

Secondary checks include the corresponding contrasts with true focal length, each repeated genuine support and mismatched supports, intact performance against the plane, and the prior [5% development screen](reference-protocol.md) in both arms. Report relative gains from means. These checks do not decide the primary question. No claims about independent training runs or attribution.

## Stopping rule

One CPU preparation job and one frozen B200 job on Tidewater under def-jacobson, estimated 0.04 GPU-hours with a five-minute limit. No sweep. Use the findings to guide the next geometry model and record separate errors for future attribution. Keep the prior proxy retired and [v1](transfer-protocol.md) unchanged. No training or adaptations.
