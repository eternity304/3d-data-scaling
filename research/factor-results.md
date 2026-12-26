# What changes frozen VGGT-Ω camera error?

26 December 2026 · [Design](factor-protocol.md) · [CPU controls](factor-prepare-28601/summary.json) · [Frozen predictions](factor-frozen-28603/predictions.npz) · [Full results](factor-frozen-28603/summary.json)

**Larger turns and shorter focal lengths produced the largest average changes in rotation error. Turn sign mattered most for translation direction.** Every intact translation-direction failure occurred when travel and rotation reinforced image motion. The sign is defined relative to the camera path. It does not designate a fixed left or right turn.

![Paired rotation contrasts with errors for each camera setting](factor-frozen-28603/contrasts.svg)

## Four prespecified contrasts

The frozen [416 reproduction checkpoint](omega-diagnostic.md) processed 384 intact four-view clips and 384 matched texture changes. We crossed all 24 camera settings within each of 16 fresh synthetic layouts. Each row averages over the other settings. The intervals are pointwise 95% bootstrap intervals from 5,000 paired resamples of entire layouts stratified by travel axis. Each setting has 48 anchor–support pairs. The 16 layouts are the sampling units.

| Factor | Mean rotation errors | Difference in degrees | 95% interval |
|---|---|---:|---:|
| Large minus small turn | 3.03° vs 1.52° | +1.51° | +1.32 to +1.72 |
| Positive minus negative turn | 2.20° vs 2.35° | −0.15° | −0.34 to +0.07 |
| Wide minus narrow baseline | 2.96° vs 2.57° | +0.40° | +0.12 to +0.70 |
| Long minus short focal length | 1.62° vs 2.93° | −1.31° | −1.43 to −1.19 |

The two turn magnitudes were 0.145 and 0.035 radians per step. Mean error divided by true angle was **0.40** for large turns and **0.81** for small ones. The large turns were harder under a fixed angular tolerance and easier in proportional terms. A fixed 2° threshold alone obscures that distinction. The sign interval includes zero, so this panel leaves the average rotation-error effect of sign uncertain.

## Travel and turn interact

The following are secondary checks. A rotation passes at ≤2°, and a translation direction passes at ≤15°. Joint success requires both on moving pairs. For zero travel we score rotation alone. There were no undefined moving directions.

| Nominal travel | Mean rotation error | Rotation passed | Direction passed | Joint success |
|---|---:|---:|---:|---:|
| Zero | 1.30° | 311/384 | — | 311/384 |
| Narrow, 0.16 | 2.57° | 165/384 | 254/384 | 119/384 |
| Wide, 0.72 | 2.96° | 164/384 | 340/384 | 155/384 |

The wider baseline increased mean angular error but improved joint success through more reliable travel estimates. Across both moving baselines, 274/768 intact pairs passed jointly, versus 49/768 after changing the support textures. Across the full panel, the texture change raised mean rotation error by 1.67° (95% interval 1.44–1.90°).

| Turn sign | Narrow direction passed | Wide direction passed | Overall direction passed |
|---|---:|---:|---:|
| Negative | 192/192 | 192/192 | 384/384 |
| Positive | 62/192 | 148/192 | 210/384 |

The paired direction gap was −45.31 percentage points (95% interval −52.86 to −38.02). An exploratory calculation from camera centers in the anchor frame gave the same aggregate counts. The two measures differ on some individual pairs. On-axis angular gain, where one means the correct amount of turn, averaged 1.64 for negative turns and 1.13 for positive turns. With no travel the corresponding means were much closer at 1.33 and 1.35.

The sign contrast changes the image evidence available to the model. Across moving pairs the mean of pairwise median shifts rose from 37.3 to 87.7 pixels for negative versus positive turns. Mean visible matches dropped from 577 to 498 of 676, while mean median parallax stayed close to 6.2°. These figures use the moving rows of [geometry.npz](factor-prepare-28601/geometry.npz), grouping by sign and averaging the three geometry columns over all supports. The design identifies a total effect of reversing the turn in this renderer. It cannot separate the contributions of overlap, displacement and a learned motion prior.

## Calibration checks

CPU verification found at least 200 visible samples in every pair. With exact calibration and matching, both PnP and the depth-free control passed all 1,152 pairs. The latter uses a known rotation-only regime at zero travel. Rounding support points to the nearest pixel still gave 1,152 PnP passes. With the same exact matches and true optical-axis depths, reducing the assumed focal length by 20% caused 59 failures and increasing it by 20% caused one.

| True focal length / width | Mean prediction / width | Mean absolute percentage error | Exact-match PnP passes with predicted intrinsics |
|---|---:|---:|---:|
| 0.85 | 1.502 | 76.66% | 371/576 |
| 1.20 | 1.580 | 31.81% | 506/576 |

Changing the true focal ratio by 0.35 changed its prediction by only 0.078 (paired interval 0.049–0.111). We checked horizontal and vertical focal lengths against each saved field of view. Focal summaries include all four frames. True lens changes also affect coverage and feature scale.

**Calibration errors alone can impair the geometric solver.** Substituting model intrinsics at both ends of the exact-match PnP calculation reduced success to 877/1,152. But the solver yielded mean on-axis gain 0.74, whereas the direct model averaged 1.38. They erred in opposite directions on average. The solver uses privileged matches and anchor depths. This comparison cannot tell us what would happen inside the frozen model if it received the true calibration.

## Decision

An exploratory CPU check looked for at least one negative-turn counterpart for each positive-turn pair. It matched baseline, magnitude, lens, travel axis and support step exactly, allowing layout changes and reuse. Only **53/384** pairs had a counterpart within 10 pixels of median displacement and 10 percentage points of visible patch fraction. Tightening both tolerances to 5 left 20 pairs. Relaxing both to 20 yielded 136. No large-turn cell had a match at the middle tolerance. These descriptive tolerances were chosen after the frozen results. There is too little overlap to estimate a general direction effect at fixed image motion from this archive.

Keep camera TDA and pretraining scale-up on hold. Next cross positive and negative travel with both turn signs on fresh layouts. Check whether the failure follows reinforcing motion when travel reverses. Use CPU rendering to vary scene depth and obtain overlapping displacement and visibility before any frozen test. Any new model training belongs on Trillium.

## Reproduction

CPU job 28601 used a050bb2, frozen job 28603 used 19e1e39. Both completed on Tidewater under def-jacobson. Private scratch directories are runs/factor-prepare-28601 and runs/factor-frozen-28603. The archives contain [input hashes and configuration](factor-prepare-28601/manifest.json), geometry, [prediction provenance](factor-frozen-28603/manifest.json), camera codes, extrinsics, intrinsics, environment and revision. Array order follows the input manifest, then intact and swap, then the four frames. No training or reserved data.

From the repo root, use the recorded Python, NumPy, PyTorch, Pillow and OpenCV environment. Replaying the archived outputs requires no GPU or external datasets.

```bash
source scripts/cluster-env.sh
module load python/3.11.5 cuda/12.9 opencv/4.10.0
source "$GEOMETRY_ROOT/venv/bin/activate"
python3 -B -m omega_pilot.factor_gate research/factor-prepare-28601
python3 -B -m omega_pilot.factor_overlap research/factor-prepare-28601
python3 -B -m omega_pilot.factor_report research/factor-frozen-28603
python3 -B -m omega_pilot.factor_plot research/factor-frozen-28603/summary.json > /tmp/factor-contrasts.svg
```
