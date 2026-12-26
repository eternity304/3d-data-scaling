# Stage 3B • Can a new readout learn from post-release photos?

Locked 26 December 2026 before feature extraction. Estimate incremental training utility for a new relative rotation readout on fixed camera features. The released projection remains a separate frozen reference. This experiment cannot recover the influence of the original pretraining images.

**Amendment before inference.** The user prioritized [end-to-end pretraining](pretrain-protocol.md). CPU preparation is complete. No features extracted. Keep the sites closed for now. Any future reassignment needs to be recorded before outcomes are computed.

## Time and splits

The [training description, §3.5.1](https://arxiv.org/html/2605.15195v1) includes common public collections such as CO3Dv2 and DL3DV. Public upload date alone would leave open the possibility of older captures. The [exact 416 reproduction file](https://huggingface.co/facebook/VGGT-Omega/blob/1041e80fc0e911235d3426b0a3d9a81075111a53/vggt_omega_1b_416_reproduce.pt) has a [file commit](https://huggingface.co/api/models/facebook/VGGT-Omega/tree/main?expand=true) dated 2026-09-08 22:03:04 UTC, SHA-256 e900833330eb0e570e10543e6108d0dd704fa7c8dbc32738a645987875298896. See the [reproduction report](https://github.com/facebookresearch/vggt-omega/blob/main/reproduction.md).

| Photos and solved poses by Matthew Guertin, 2026 | Date | Role | Four-view clips |
| --- | --- | --- | ---: |
| [Früen Mill](https://huggingface.co/datasets/l2labs/abandoned-graffiti-mill-photogrammetry) | Oct 11 | train | 64 |
| [Thirteen Mission Waypoint Drone Survey, Plymouth](https://huggingface.co/datasets/l2labs/plymouth-mn-residential-survey-photogrammetry) | Oct 22 | score and check learning | 16 |
| [Stillwater Lift Bridge](https://huggingface.co/datasets/Matt1up/stillwater-lift-bridge-photogrammetry) | Oct 31 | validation only | 24 |

[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Changes include sampling, reversal, resizing, rectification and conversion to relative poses. Separate rights apply to graffiti. Retain photographs, pose files, GPS metadata and features in private scratch. The [manifest](drone-manifest.json) records pinned revisions, SHA-256 checksums, EXIF DateTimeOriginal, order and roles. EXIF dates agree with filenames and author reports on all 416 distinct images. Assuming accurate dates, these exact frames postdate the weights. Earlier photographs of the same landmarks, similar drone trajectories and scene categories remain possible. Shared photographer, geography and correlated clips limit generalization. Poses are photogrammetric estimates.

## Reproduction

From the clone, source scripts/cluster-env.sh and activate the project Python 3.11.5 environment. Run `python -B -m omega_pilot.drone_data "$GEOMETRY_ROOT/datasets/probe/october"` on the login host for the public HTTPS downloads. Use the exported COLMAP poses only, which already exclude the mill's six suspect cameras. Partition each sorted list of registered names into nonoverlapping fours. Keep positive gaps up to five seconds per adjacent pair. Draw half with maximum pairwise rotation below 3° and half in [5°, 35°). Seeds 30200–30202 in table order. Reverse alternating clips in each bin. Never select on model outputs.

Submit scripts/drone-prepare.sbatch with --account=def-jacobson after a test-only submission. CPU checks photo and calibration hashes, decodes JPEG at quarter scale and remaps FULL_OPENCV to a 480 × 368 virtual pinhole with centered principal point and focal length 396 pixels. Reject any out-of-frame sample. Use RGB scaled by 255 to [0,1] and COLMAP world-to-camera rotations. The first camera anchors each clip. Hold out the bridge from all normalization, training, scoring and tuning. Existing ETH3D reserves and gallery remain closed.
