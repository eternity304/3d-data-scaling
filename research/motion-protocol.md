# Does changing camera direction separate attribution gradients?

Locked 25 December 2026 before new model outputs. This diagnostic reuses the [regime study](regime-results.md) development scenes and its [optimizer and balanced masks](regime-protocol.md). No unseen synthetic replication claim.

## Matched design

Reuse the 416 checkpoint, seed 530, cached job 28370 and its pool IDs 10 to 17. Preserve 16 training and eight evaluation scenes per pool, omit the scoring scenes. Retain both baselines and compare each original +x pool against its assigned direction. Assign +x to 10–11, −x to 12–13, +y to 14–15 and −y to 16–17 in OpenCV axes. Scale the vector by the original signed offsets and turn toward the same focal point. Verify unchanged anchors. Rotation, translation and occlusion move together. Independent turn and focus are CPU fixtures only.

Primary diagnostic is mean cosine between distinct 32-tuple training angle gradients for matching paths minus that for mismatched paths. Subtract the same statistic with the same labels on the all-+x original data. Count each unordered pool pair once. A contrast above 0.1 and lower cosine than the original in at least five of six within-pool redirects (original versus redirected cosine below 0.9) warrants studying motion-specific targets. Report opposite and orthogonal paths separately. This is a screening threshold. Pool pairs share scenes across comparisons and there are only two pools per direction. Avoid treating pairs as independent replicates.

## Does separation improve decisions?

Before reading outcomes, forecast the four-step AdamW parameter decrease for each arm using training gradients frozen at initialization. Score it against each pool's training angle gradient. Compare own, one other matched pool, two opposite and four orthogonal sources. Average losses from individual sources within each group. Use the same assignments for original and varied conditions. Each pool has 24 complementary pairs and two orders. Evaluate mean angle over 16 evaluation tuples, then compute excess over the better arm, splitting prediction ties. Primary utility contrast is mismatched minus matched excess, corrected by the all-+x contrast. Weight each mismatched source equally. Report random half-gap, hit rate and per-pool effects. A mean corrected gain of at least 0.0001° positive in six or more pools merits fresh replication. No policy adoption here.

## Real-image stress test

Use the public [ETH3D SLAM training sequence cables_2](https://www.eth3d.net/slam_datasets) only for evaluation. T. Schöps, T. Sattler and M. Pollefeys, *BAD SLAM: Bundle Adjusted Direct RGB-D SLAM*, CVPR 2019. [ETH3D attribution and terms](https://www.eth3d.net/) specify [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). Keep imagery and features private for noncommercial research. Archive [cables_2_mono.zip](https://www.eth3d.net/data/slam/datasets/cables_2_mono.zip) SHA-256 cf6e2d74a606b021bb90d0426ad3fd651bf9efbc60220d7c462cf1c8836375ee.

Follow the [format documentation](https://www.eth3d.net/slam_documentation). Use 0-based frame indices 12k + (0,3,6,9) for k from 0 through 7. Interpolate bracketing poses over at most 11 ms with linear translation and sign-corrected normalized linear quaternion interpolation. Invert camera-to-world. Crop each undistorted RGB image to the largest square centered on the calibrated principal point and bicubic resize to 416. No depth inferred for labels. Re-evaluate the same decisions against mean rotation error on these eight windows. Also report frozen model angle and mean change across arms. A single short clip cannot establish cross-scene generalization. No real frame enters a score or update.

## Resource decision

Reuse 384 original tuples. Cache 288 changed tuples and eight real windows in one B200 job on def-jacobson. Based on 126 seconds for 512 tuples, allow roughly 0.03 GPU-hours with a five-minute cap (0.0834 hours). Finish all decisions on CPU. No sweep or automatic follow-up.
