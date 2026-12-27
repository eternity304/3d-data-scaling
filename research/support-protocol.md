# Do distinct support views help recover the anchor?

Locked on 26 December 2026 before scoring. This is a development screen for the small proxy. The [registered attribution protocol](transfer-protocol.md), its twelve future runs and its layouts remain separate. The [previous depth audit](pretrain-results.md) held camera calibration fixed. Here we measure the actual anchor point output including the model's predicted focal length.

## Models and inputs

Use every final step-1,000 width-64 joint state from the three generalization studies. Six groups comprise 200 and 2,000 layouts ([two seeds each](pretrain-results.md)), random and balanced batches ([four each](balance-results.md)), and fixed and diverse textures ([four each](texture-results.md)). The [memorization study](fit-results.md) used only one motion axis per layout with two layouts and included camera-only and width interventions. Exclude that entire study. Verify the 20 archived state hashes and training metadata before scoring. No fitting or outcome-based selection.

Use fresh repository-rendered layouts 880000–880015. Each uses the [transfer grid](transfer-protocol.md) of two axes, two baselines, two travel signs and two opposing/reinforcing conditions, with fixed focal ratio one, native supports at steps −1, 0.55 and 1.25, and turn magnitude 0.145 radians per step. Render 64 px square, round RGB to uint8 and divide by 255. Divide translation and optical-axis depth by six exactly once. No real data, external weights or reserved evaluation scenes. Hold the anchor image and target fixed within each layout.

1. Intact uses three distinct views.
2. Repeat fills every slot with the anchor.
3. Redundant repeats the first genuine support in the three support slots.
4. Mismatch uses the next layout cyclically at identical motion.
5. Repeat the second or third support separately to test dependence on which viewpoint was repeated.

## Endpoint and decision

Score mean Euclidean distance of the 64 anchor points only, with predicted intrinsics, no alignment and no contribution from support targets. Verify all target patch centers are valid. Retain absolute log-depth and log-focal errors separately. Average all 16 motions per layout and all layouts equally. Report relative gain as 100 × (control mean − intact mean) / control mean. Positive favors intact views.

A group warrants independent qualification only if every seed reduces error by at least 5% versus repeated anchor, beats mismatch and beats the repeated first genuine support. Require a positive lower paired 95% bootstrap limit for mean absolute benefit versus repeated anchor and versus repeated first support, conditional on these states. Average over seeds before resampling 16 whole layouts 5,000 times with NumPy default_rng seed 880501. Use identical draws for every comparison. Report the other two repeats descriptively. Report all groups. This screen adds the genuine-support comparison for the proxy decision only. The locked v1 eligibility rule is unchanged. A screen pass would still require fresh independent model runs. If none clears, retire this training setup for point attribution and prioritize a more capable proxy. No camera attribution or further training from this job.

## Resources

CPU inference only on Tidewater under def-jacobson, one core with an eight-minute ceiling. Models from Trillium copied privately to scratch runs/views-input-v1. The four older states reside in runs/pretrain-28447. No changes to weights, no new GPU time.
