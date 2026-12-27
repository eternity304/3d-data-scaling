# 3D data scaling

Which training views teach transferable geometry? We study whether training data attribution can improve multi-view pretraining at a fixed budget.

- [Research review](research/literature-review.md) covers attribution, dense vision, geometric sampling, data efficiency and transfer.
- [Experiment plan](research/experiment-plan.md) defines the VGGT-Ω pilot, controls and decision criteria.
- [Bibliography](references/bibliography.bib) contains the primary papers. Entries for arXiv records use the first submission year.
- [Handoff](HANDOFF.md) records project state, cluster setup, upstream code and the next test.
- [Agent instructions](AGENTS.md) describe how to continue the work.

## What happens when images lose detail?

[Same-render comparison](research/detail-results.md) and [paired uncertainty](research/detail-29775/reference.svg). Downsampling hurt anchor reconstruction on every layout, yet the apparent benefit of additional views grew because repeating the anchor suffered more. Known-focal scoring reversed the contrast. [Paired training runs](research/paired-utility.md) illustrate why attribution needs both error components.

## How much do distinct views help?

[Released VGGT-Ω reference](research/reference-results.md) and [paired intervals](research/reference-29654/reference.svg). Three distinct supports cut native anchor error by 9.39% versus a repeated anchor and 3.88% versus a repeated genuine support. Resizing 64 px images to 416 px reduced the first gain to 3.24%. The release had higher absolute error than the [small proxies](research/support-results.md), which failed to show a consistent 5% gain.

## Trillium motion-balance pilot

[Results and replay](research/balance-results.md) and [figure](research/balance-1656048/balance.svg). In four paired runs per policy, balancing motion inside every batch yielded 0.155% joint pose success versus 0.138% for coupled random batches. Both policies predicted nearly stationary cameras. Camera attribution remains on hold.

## Travel reversal and original VGGT-Ω baseline

[Matched comparisons](research/reversal-results.md) and [figure](research/reversal-frozen-28641/reversal.svg). Both frozen releases made more translation-direction errors when travel and rotation reinforced image motion. On identical 416-pixel inputs, the original weights achieved 53.71% joint pose success versus 35.09% for the reproduction weights. The original release scored 54.56% at native 512 resolution.

## Controlled camera diagnostic

[Results and reproduction](research/factor-results.md) and [paired contrasts](research/factor-frozen-28603/contrasts.svg). Larger turns increased rotation error by 1.51° and longer focal length reduced it by 1.31°. Reversing the turn relative to travel changed translation-direction accuracy by 45 percentage points.

## Frozen VGGT-Ω diagnostic

[Results](research/omega-results.md) and [paired figure](research/omega-frozen-28569/diagnostic.svg). The released checkpoint recovered 65/192 mixed-motion poses with intact textures and 19/192 with swapped support textures. Rotation alone accounted for 101 of the 127 intact failures.

## Oracle camera reconstruction

[Results](research/oracle-results.md) and [precision plot](research/oracle-precision.svg). Both calibrated solvers recovered all 768 primary poses from exact matches. With correct 8-pixel patch labels, only 18.23% passed with true anchor depth and 5.73% without.

## Patch correspondence

[Layer study](research/retrieval-results.md) and [retrieval figure](research/retrieval-28493/layers.svg). On large shifts the pilot's trained final features retrieved fewer correct matches than their own initializations. The study includes paired texture changes, attention heads and camera-token checks.

## Frozen geometry diagnostics

[Stage 1 results](research/stage1-results.md) and [trajectory figure](research/stage1-28470/curves.svg). The small transformer missed opposite camera directions that an RGB correspondence check could recover on the simulator. Camera attribution remains on hold.

## Small-model pretraining

[Matched-token pilot](research/pretrain-results.md) and [experimental design](research/pretrain-protocol.md). Increasing the number of synthetic scenes from 200 to 2000 improved point prediction. Camera accuracy failed the stationary baseline. [Post-checkpoint drone captures](research/drone-protocol.md) remain reserved.

All from-scratch training belongs on Trillium. Tidewater permits small fine-tuning of existing checkpoints. See the [handoff](HANDOFF.md) for access status and compute limits.

## Stage 3A · Learning rate and direction

[Actual updates and matched direction checks](research/dose-results.md) show that the three-scene average can improve while one real scene consistently worsens. First-step optimizer scaling changes the direction of transfer. Keep the frozen checkpoint as the reference.

## Real-data reference

[ETH3D poses on three scenes](research/eth3d-results.md). The unadapted VGGT-Ω checkpoint averaged 1.323° rotation error. Synthetic head updates degraded all three scenes despite improvements on development queries. Keep the ten remaining scenes outside model evaluation. [Reproduce from measurements](research/eth3d-replay.md).

## Paired validation and test scene

[Exchanging recipients of a fixed deletion](research/specificity-results.md) separates scene and camera specificity. Gradient cosine, activation cosine, trajectory and TRAK passed both controls. The [gallery test scene](research/gallery.md) independently varies travel, yaw, foreground occlusion and color. Only the preview layout has been rendered for inspection.

## Stage 2.5 · Comparing attribution methods

[Eleven methods and a damping check](research/benchmark-results.md) use the same independent scoring and evaluation schedules. Trajectory scored highest on random deletion ranking and the TRAK adaptation had the largest mean targeted effect. Neither clearly improved both outcomes over gradient cosine. [Reproduce the comparison](research/benchmark-replay.md) from archived measurements.

## Stage 2 · Order-averaged attribution

[Independent comparison with gradient cosine](research/ensemble-results.md). Averaging predictions across 16 schedules improved the trajectory method's ranking on 16 separate evaluation schedules. The comparison did not establish an advantage over cosine, whose top choices were more stable. See the [locked protocol](research/ensemble-protocol.md) and [archived replay](research/ensemble-replay.md).

## Stage 2 · Training order sensitivity

The [order diagnosis](research/order-results.md) traces most of the order-dependent change in removal effects to epoch one. Early and later contributions oppose each other, and AdamW's adaptive scaling strongly affects the resulting ranking. [Reproduce the analysis](research/order-replay.md) from archived measurements. A single-run ranking is still unsuitable for future data selection.

## Evidence from the LLM attribution benchmark

Start with the [results and decision](research/tda-results.md), [protocol](research/tda-protocol.md) and [replication](research/tda-repeat.md). We verified five published GPT-2 statistics against EleutherAI's released measurements. On VGGT-Ω the same-order removal ranking was strong, but it did not transfer reliably to other training orders. Keep large-scale data selection on hold.

The [direction study](research/motion-results.md) and [mixture controls](research/mixture-results.md) are earlier exploratory tests of assignment choice.

## Prospective comparison of scoring cameras

[Eight fresh scene pools](research/regime-results.md) showed little average benefit from switching scoring views to match evaluation. Read the [protocol](research/regime-protocol.md), [measurements](research/regimes-28370) and [CPU replay instructions](research/regime-replay.md).

## Balanced rotation experiment

The [follow-up study](research/balanced-results.md) holds the number of wide views fixed per batch. The AdamW update predictor improved selection, with a small absolute effect. The [measurements](research/balanced-28355) and analysis can be checked offline.

## First controlled experiment

The [VGGT-Ω pilot and replication](research/pilot-results.md) measured final-layer adaptation on synthetic scenes. The primary gradient ranking was inconsistent across scene pools. Read the [protocol](research/pilot-protocol.md) and [reproduction instructions](research/reproduce.md) before extending it. All per-scene metrics are available for [offline analysis](research/runs).

## Local checks

Run `python3 -m unittest discover -s tests -v` from the repository root. Use Python 3.11 with NumPy and Pillow for the archived analyses and camera tests. Use the [pilot environment](research/reproduce.md) for all geometry and model tests. No tests require GPU allocation or credentials.
