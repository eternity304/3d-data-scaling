# What the released data show about camera motion

26 December 2026. In four size-selected [uCO3D](https://arxiv.org/abs/2501.07574) scenes, translation and rotation contributions opposed one another in **1,474 of 1,486 usable frame pairs**. The [synthetic intervention bank](transfer-protocol.md) has verified motion labels, but sign and displacement separate together. We can test whether changing the training clips helps. These measurements cannot explain why the original and reproduction checkpoints differ.

![Observed counts and planned displacement ranges](motion-audit.svg)

## Evidence chain

The [training release](https://github.com/facebookresearch/vggt-omega/blob/48b23c8ce72c9a8fcf987f0d7f43d8e4870759f6/training/README.md) identifies the reannotated collection as a source. Its [default recipe](https://github.com/facebookresearch/vggt-omega/blob/48b23c8ce72c9a8fcf987f0d7f43d8e4870759f6/training/config/default.yaml) explicitly names the sequence list. All 12 probed archive members matched by full ID. We used byte ranges to download four complete nested archives (620,892,160 bytes combined), selected before pair scoring. [The inventory and frame records](uco-29523/audit.json) retain candidate offsets, byte sizes, selected hashes, names and indices. The [audit protocol](uco-protocol.md) documents selection, versions and usage terms.

All 434 listed frames decoded with aligned image and depth raster sizes, matching file stems, valid camera tables and proper rotations. File numbers can skip. Pairs use offsets in the JSON index. We compared projected RGB against the same pixel locations without warping, on the identical depth-consistent sample. Projection gave lower error in 1,416 pairs (95.3% of usable pairs). This checks consistency. The annotations are estimates, not independent ground truth.

**Individual exposure is unknown for both weights.** A scene match establishes release eligibility. Neither the pinned source nor the [reproduction report](https://github.com/facebookresearch/vggt-omega/blob/48b23c8ce72c9a8fcf987f0d7f43d8e4870759f6/reproduction.md) establishes access to a particular scene or sampled pair by a particular checkpoint. Exact historical attribution would require additional evidence such as versioned training manifests and realized sample logs.

## Motion evidence

Of 1,524 forward pairs, 38 had fewer than 32 matched grid points. All qualifying pairs had a defined alignment. Each row below uses only qualifying pairs for its medians. Visibility is the fraction of valid anchor samples passing the projection check. Strength is the normalized second singular value from the [known-rotation observability check](uco-protocol.md).

| Index gap | Usable / total | Opposing | Median alignment | Median parallax | Median visibility | Strength |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 430 / 430 | 424 | −0.965 | 2.36° | 77.6% | 0.0059 |
| 4 | 417 / 418 | 414 | −0.975 | 10.31° | 67.7% | 0.0245 |
| 16 | 356 / 370 | 353 | −0.985 | 39.05° | 56.2% | 0.0735 |
| 32 | 283 / 306 | 283 | −0.986 | 47.89° | 60.2% | 0.0704 |

The rotation-first decomposition can produce very large flows near a projection horizon. As an exploratory check, 549 of 560 pairs with rotation at most 10° still showed opposition. Larger lags have different visibility selection. The four scenes contribute unequal numbers of correlated pairs. Small compressed size and prefix order are selection factors. This audit gives no estimate of mixture prevalence in the full release. See [per-scene and per-lag results](uco-29523/summary.json).

## Attribution preflight

The [locked plan](transfer-protocol.md) contains 128 base clips, their 128 alternatives, 256 capability checks and 256 queries. All 2,304 support poses had sufficient overlap and the expected sign. The two schedules per comparison share geometry at the anchor and camera centers at every support. The 32 masks each affect eight slots. Sixteen preserve sign counts, allowing a check for information beyond the aggregate mix.

| Synthetic training variants | Mean alignment | Mean parallax | Mean visibility | Normalized displacement range |
|---|---:|---:|---:|---:|
| Opposing | −0.937 | 6.55° | 83.8% | 0.030–0.129 |
| Reinforcing | +0.929 | 6.31° | 67.8% | 0.170–0.418 |

These values are averages of support statistics within clip and then over clips, except ranges across clips. **No common displacement range exists here.** A regression adjustment cannot create that overlap. Preserve the locked substitution experiment for its total effect. A separate design with overlapping displacement, parallax and visibility is needed for any sign-specific mechanism claim. The [released model contrast](reversal-results.md) was for translation direction. A positive anchor-point effect would establish a different, narrower result.

No base model passed a multiview check as part of this audit. No training occurred. Test point competence with frozen models on development layouts before provisioning the registered independent runs. Keep final evaluation reserves separate. No attribution ranking is validated.

## Provenance and offline checks

Tidewater job 29523 at 2c2ac95 used one CPU for 44 seconds. Job 29526 at aabe74d rendered and checked the synthetic bank on one CPU for 8 seconds. Both used def-jacobson and exited 0, total 79,092 weighted seconds at billing 1,521. No GPUs. The private originals are under scratch 3d-data-scaling/datasets/uco3d-56f6662a, runs/uco-29523 and runs/transfer-geometry-29526. The original geometry preflight used the unmodified renderer. The archive includes the [descriptor arrays](transfer-v1/geometry.json) and [design](transfer-v1/design.json).

With the repository environment active, these commands check the archive and the benchmark mechanics. They require no network or model weights.

```bash
source scripts/cluster-env.sh
python3 -B -m omega_pilot.uco_report research/uco-29523/audit.json
python3 -B -m unittest discover -s tests -p 'test_uco*.py' -v
python3 -B -m unittest discover -s tests -p 'test_transfer*.py' -v
python3 -B -m omega_pilot.motion_audit_plot research > "$GEOMETRY_ROOT/motion-audit-replay.svg"
```

Only for intentional reacquisition, use omega_pilot.uco_source with the pinned upstream path and a private scratch directory. It uses huggingface_hub 2.7.0 and httpx2 2.17.0 as installed under datasets/probe/hf in this environment. Check hashes against the archived inventory before accepting another download. Do not log authorization headers or temporary signed URLs.
