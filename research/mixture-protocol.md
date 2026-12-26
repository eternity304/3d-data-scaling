# Forecasting mixed camera motion

Locked 25 December 2026 before the new masks were evaluated. The [camera swap](motion-results.md) motivated this experiment. We know the endpoint behavior on earlier assignments. This is a new-assignment test on reused development scenes. It cannot confirm transfer to new scenes or models.

## Fixed design

Use [motion study](motion-protocol.md) pools 12–17. Use the same model checkpoint, synthetic seeds, 32 candidate tuples per training pool, 16 held-out evaluation tuples per direction, two orders, four AdamW steps, and last quaternion projection. Reuse jobs 28370 and 28374. Replay in float64 on one CPU thread. No further GPU allocation or real-image evaluation.

Select 48 new unordered complementary pairs per pool, excluding both orientations of the 24 prior pairs. Every batch of four still has two wide views. Enumerate the existing balanced design in its original order and draw without replacement using Python Random seeded with 91200 + pool. Reverse the orientation of each sampled pair by a fair random bit from that stream. Use consecutive groups of four pairs for a second test that selects one of eight assignments. These are fixed choice sets. Use both batch orders separately.

For each pool, train on its redirected path and score using the other pool with that same assigned path. The two scoring directions are original +x and redirected, over the same 16 partner scenes, each observed at both baselines. Keep the evaluation scenes out of all scoring. Let p denote the redirected fraction of the target. Forecast the weighted mean reduction in rotation error, combining unnormalized endpoint angle gradients with coefficients (1−p, p). Use the existing frozen-gradient AdamW update forecast. Evaluate against the same convex combination of the two actual mean arm errors. Mix before selecting and before computing excess error. We supply p exactly, a favorable assumption.

## Outcomes and decisions

Primary grid p = 1/8, 2/8, 3/8, 5/8, 6/8, 7/8. Midpoint and endpoints are checks only. Compare the correctly weighted rule to equal weighting on the identical scoring data. Also report always +x, always redirected, choosing the majority direction, swapping weights, training candidates alone, training gradient norm, mean absolute camera turn, mean visibility (deterministic 96-pixel proxy using the same scene seeds), and uniform random choice. Higher scores win. Resolve exact ties by averaging the tied arms' errors.

Primary outcome is mean excess error above the better of two assignments in degrees. Secondary outcome is excess above the best of eight. Weight grid values, orders, and pools equally. Report pair hit rate with the prior 0.000001° tolerance. Show pool effects, and omit each reciprocal partner pair in turn because the two pools share scoring sources. Avoid treating weights, orders or draws as independent replicates.

Screen for a follow-up on fresh scenes only if equal minus weighted excess exceeds 0.0001° overall, is positive in at least five of six pools and stays positive when dropping any partner pair. Require lower mean excess than training-only and both geometry baselines. Separately check if the eight-way comparison favors weighting. This screen does not establish practical value.

## Sensitivity and query budget

Evaluate weight errors of ±1/8 and ±2/8, clipped to [0,1], averaging the two signs. For calibration budget, reuse per-scene forecast contributions and subsample 1, 2, 4, 8 or 16 partner scenes. Each costs four cached tuples across two directions and two baselines. Use 64 nested permutations per pool from Python Random seeded with 91300 + pool, shared across orders and mixtures. Compare equal and correct weights at identical budgets. Report means over draws, without counting them as new scenes. Flag the smallest budget with mean pair excess within 0.0001° of full scoring and a positive weighting gain. This is an exploratory cost screen.

Predictions and measured arm means must be written separately. Validate the full gradient by averaging the 16 scene forecasts and compare with the direct gradient. Reconstruct the main contrasts from the saved rows and check that every assignment is new.
