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

## Locked before training

The 417,352-parameter proxy uses width 64, four heads, four frame/cross-view attention pairs, one camera token and two registers per frame. Every fourth cross-view block mixes only these special tokens. Use a learned patch embedding, shared spatial positions and distinct anchor versus support tokens. Train all weights from random initialization with no pretrained encoder. There is no support index input. Predict relative rotations from normalized (1,x,y,z), translations relative to the anchor, a shared focal length and per-patch depths. Use camera-to-anchor unprojection of corresponding patch centers. The primary statistic is mean Euclidean point error in the fixed scene units above. No test alignment. The objective sums this error, log-depth MAE, squared log-focal error and ten times each of elementwise rotation and translation MSE on supports. Record average angular error in degrees separately.

For seeds 74001 and 74002 pair the same initial weights across sizes. Train 1000 AdamW updates of 20 clips each, 5% linear warmup then cosine decay to zero, peak 0.0002, weight decay 0.01, default betas and gradient clipping at norm 1. FP32. Shuffle complete epochs with seed + 10000. Each run processes 5,120,000 patch tokens plus 240,000 special tokens. The 200 and 2000 arms receive 100 and 10 passes respectively. Archive state, moments, order and checksums at updates 0, 100, 500, 900, 1000. The schedule is deterministic and has no dropout. Report all four runs even on failure.

### Decision rule

Use 128 score scenes and the first 128 training scenes as diagnostics. At update 1000 require both large runs to improve point error on score over initialization, a train-mean patch map with train-mean focal and stationary cameras, and a cyclic shift of entire RGB clips against labels. Require lower intact angular error than cyclically permuting support images within clips and than stationary cameras in both seeds before interpreting camera TDA. Compare data size only at matched steps and report paired differences. Two seeds screen for a consistent direction. They cannot establish statistical significance. No size extrapolation, no additional GPU sweeps. A failed camera check calls for investigating motion or representation shortcuts before multi-view TDA. Passing the point check alone permits a point-only attribution diagnostic.

### Cost

Historical pilot submission at 9beac2e used data job ID 28445, --account=def-jacobson and --test-only before submission. The subsequent user instruction prohibits repeating any from-scratch run on Tidewater. Use the [archived outcome](pretrain-28447.json) for offline analysis. The current guarded submission template needs environment and resource verification on Trillium before use. One B200 for all four runs, estimated 0.02–0.04 GPU-hours including startup, hard cap 0.067. The allocation answers whether the surrogate learns and whether more distinct training scenes help at fixed tokens. No GPU needed for data generation. Do not open the validation split here.
