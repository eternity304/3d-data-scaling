# Learning geometry from random initialization

26 December 2026. The user requested a small pretraining experiment suitable for training data attribution. This supersedes the proposed frozen-feature pilot.

## Reference and limits

[VGGT-Ω Fig. 1, §§4.1–4.3 and DINO Initialization](https://arxiv.org/pdf/2605.15195v2) varies data from 2K to 2M sequences and models from 200M to 10B parameters at approximately matched tokens. The paper describes a trainable DINOv3 initialization and reports 4–8× more steps in its scratch experiment. That multiplier need not transfer here. The ablation measures 3D point distance, combining camera and depth errors. We adopt the equal-token comparison and a joint point metric on a much simpler task. Two data sizes cannot establish a power law. A randomly initialized proxy needs its own empirical learning checks.

## Fixed data and comparison

Use the project's procedural ray caster with new scene seeds, independent path seeds offset by 100000 and exact labels. No external image license or pretraining exposure. For each scene, sample signed travel axis, baseline uniform in [0.12,0.8] and turn independently in [−0.16,0.16] radians per path step. Randomize support order with a fixed anchor. Quantize RGB to uint8. Use 64 × 64 pixels, four views, 8 × 8 patches. Use the depth at zero-based pixel 4 of each patch axis, accounting for half-pixel centers. Divide translations and depth by the same fixed 6 scene units. This renderer uses textured frontoparallel planes, constrained camera motions and simplified occlusions. Marginal cues may solve parts of the task.

| Role | Seeds inclusive | Use |
| --- | --- | --- |
| Train | 710000–711999 | First 200 vs all 2000 sequences |
| Score | 720000–720127 | Development diagnostics and TDA queries |
| Validate | 730000–730127 | Keep closed until the intervention design is frozen |

Save per-sequence seed, support permutation, motion and labels in private scratch. No drone, ETH3D or gallery frames enter optimization or pilot selection. To prepare, source scripts/cluster-env.sh and submit scripts/pretrain-data.sbatch on def-jacobson after test-only. Cache this sample once. Pair initializations, updates, resolution and batch sizes. More repetitions in the smaller arm are intrinsic to the fixed-token question. Compare a fresh model trained end to end in each arm. Keep any later pretrained comparison separate.
