# Separating camera motion and focal length

26 December 2026. Locked before the CPU panel. The [first frozen experiment](omega-results.md) coupled small turns with positive sign and large turns with negative sign. Averaging angular error divided by true turn across its intact mixed pairs gives 0.82 for +0.035 versus 0.49 for −0.145, despite worse absolute errors for the latter. Track signed response alongside the fixed 2° threshold.

## Intervention and hypotheses

Cross 16 new layouts (770000–770015, even horizontal and odd vertical) with nominal baselines 0, 0.16, 0.72, magnitudes 0.035 and 0.145 radians per step, signs − and +, and true focal lengths 0.85 and 1.20 times the 416-pixel image width. Use the [same renderer](../omega_pilot/scene.py) and steps −1, 0.55, 1.25. Sign is relative to travel along the chosen axis. At zero baseline it simply reverses the turn. The design has 384 four-view clips and 1,152 anchor–support pairs per appearance. Repeat with support textures changed together (seed +100000), fixed anchor and identical geometry. Hold layout, textures and pose fixed across lens settings. The lens intervention also changes image coverage, scale and visibility.

1. Larger turns could expose increased absolute error even with constant fractional response. Compare large minus small at both signs and report signed angular gain.
2. Relative direction could matter because rotation reinforces or cancels translational displacement. Compare positive minus negative within baseline and separately under pure rotation.
3. Translation could disrupt rotation. Compare each moving baseline against zero and wide against narrow. Score translation direction only where defined.
4. Focal length could change motion estimates. Compare long minus short and evaluate predicted focal error. Changing the actual lens and supplying wrong calibration to a solver answer different questions.

## CPU controls and gate

Record visibility at the central pixel of each of 676 anchor patches, median pixel shift and median angular parallax between rays in the anchor frame. Use the prior 0.5% depth check. Archive the visible depths for reconstruction. Run calibrated PnP with exact correspondences and true anchor depth, then round targets to a one-pixel grid. Change the assumed focal length by −20% and +20% at both ends with the exact same visible matches and depths, unprojecting the anchor again. Check exact depth-free recovery with an essential matrix on moving pairs and a rotation-only solver on known zero travel. See the [solver definitions](oracle-protocol.md).

Use one CPU on def-jacobson. Verify the full design, cache hashes, texture pairing, at least 32 visible matches per pair and at least 99% exact calibrated PnP success within each condition before frozen inference. Inspect any failures of the depth-free control separately. No tuning or replacing failed cells. If these checks pass, one frozen inference job with the previous pinned 416 checkpoint and input scaling can resolve the coupled factors. Budget one B200, three minutes maximum with no training. Use scratch first and check fair share, queue and test-only before submission. No reserve data.

## Outcomes

Use direct camera predictions relative to the predicted anchor. Save all camera encodings, extrinsics and horizontal and vertical focal lengths. Primary outcome is mean intact geodesic rotation error in degrees. Estimate four planned paired contrasts averaged over the other factors, large minus small, positive minus negative, wide minus narrow and long minus short. Show 95% pointwise bootstrap intervals from 5,000 resamples of whole layouts stratified by axis, seed 750901. Use secondary comparisons for interpretation, with no selection on this panel.

Measure the signed closest rotation about the true axis divided by the true angle. One indicates correct on-axis gain, zero no response, negatives reversed direction. Report mean angular error relative to true turn, identity error, rotation pass ≤2°, moving direction pass ≤15° and joint pass (rotation only at zero travel). Count missing directions as failures. Compare intact with texture swaps. Measure fractional focal error over both axes and all four frames. Check what happens when substituting those focal estimates into the exact-match depth-assisted solver while keeping the points and poses fixed. This tests geometric sensitivity. It cannot identify an internal causal link between focal prediction and the model's direct camera output.

Archive data for offline replay. Keep scaling and camera TDA on hold.
