# Research handoff

Last checked 2026-12-26, Toronto time. Start with [AGENTS.md](AGENTS.md).

## State and next action

**Standing cluster instruction, 2026-12-26.** No from-scratch training of any size on Tidewater. Small fine-tuning of existing checkpoints is allowed. Use Trillium for scratch training and large pretraining after confirming connectivity, def-jacobson association, storage and GPU accounting. No automatic fallback. The Python entry point and Slurm template now refuse other clusters. The live Trillium scheduler name and modules still need verification.

**Controlled CPU diagnostic complete, 2026-12-26.** [Locked protocol](research/factor-protocol.md) and [CPU summary](research/factor-prepare-28601/summary.json). Job 28601 at a050bb2, def-jacobson, 137 CPU seconds (208,377 weighted). Scratch runs/factor-prepare-28601 contains 384 paired clips from 16 fresh layouts across 24 conditions. Minimum 200 visible matches. Exact PnP, pixel-rounded PnP and exact calibrated rays all passed 1,152/1,152. With focal length 20% too short, 59 failed. With 20% too long, one failed. Queue clear and user FairShare 0.193157 after CPU work.

**Next action.** CPU geometry qualifies for one bounded paired frozen comparison using scripts/factor-frozen.sbatch with argument 28601. Based on job 28569, allow ~0.03 B200-hours with a hard limit of 0.05. Compare direct rotation, signed gain, direction and predicted intrinsics against the solver. No training or reserve use.

**Frozen VGGT-Ω complete, 2026-12-26.** [Results and replay](research/omega-results.md), [figure](research/omega-frozen-28569/diagnostic.svg) and [protocol](research/omega-diagnostic.md). Independent replay confirmed the final inter-frame top-one gap on 38,400 far queries across 16 layouts. Intact 20.73%, swapped 2.16%, paired gap 18.57 points (95% interval 17.10–20.03). Earlier cross-view tokens at block 4 scored 46.24% intact. Mixed pose success was 65/192 intact versus 19/192 swapped. Pure rotation was 33/48 versus 8/48. On intact mixed motion, 101 of 127 failures missed rotation alone. The wide baseline passed all 96 translation directions. All moving directions were defined. Use this as a partial positive control. Cosine retrieval alone cannot explain the camera outputs.

Job 28569 on def-jacobson completed 04:34:03 EST. Submitted at 7c85a89, ran at 9660b03 (handoff-only difference). Private scratch runs/omega-frozen-28569 and logs/omega-frozen-28569.log. 68 B200 seconds × 21,300 = 1,448,400 weighted seconds before decay, cumulative 729 B200 seconds. Queue clear and user FairShare 0.193157 before submission and after completion. No training or reserved data. The archived arrays hold retrieval sums and angular errors. They cannot recover signed rotation bias or predicted intrinsics.

**Oracle reconstruction complete, 2026-12-26.** [Results and replay](research/oracle-results.md), [figure](research/oracle-precision.svg) and [locked comparison](research/oracle-protocol.md). Both calibrated solvers recovered 768/768 primary poses from exact correspondences. Correct 8-pixel cells yielded 140/768 with true depth and 44/768 without. The 4-pixel grid displaced stationary points. Rounding relative to anchors restored stationary controls and left 8-pixel success low (22.40% and 5.73%). Under a common robust PnP estimator the two frozen pilots passed 6 and 3 pairs versus RGB 40 and oracle labels 118. Measure localization within patches alongside retrieval. These tests do not identify the cause of the camera head failure.

**Frozen VGGT-Ω prepared, 2026-12-26.** [Design, controls and dry run](research/omega-diagnostic.md). The checkpoint hash, strict state layout, meta forward and all 80 native clip pairs passed. Use .to("meta") after construction for normalization buffers. On 38,400 far queries, layout-averaged RGB top-one fell from 43.17% to 0.46% after texture swaps. Job 28569 subsequently used this bank.

Jobs 28524 (a1d2641), 28528 (a7fc52a) and 28531 (b988dee) completed on def-jacobson in 70, 19 and 48 single-CPU seconds, respectively. Total 208,377 weighted seconds before decay. Scratch runs/oracle-28524, runs/oracle-grid-28528 and runs/omega-prepare-28531. Small archives under research with the same names. User FairShare 0.193157 at checks. Queue clear at 03:46 EST. Cumulative B200 time 661 seconds.

**Research scope.** Keep camera TDA and scale-up on hold. [Earlier TDA](research/benchmark-results.md) tested a rotation projection. Full pretraining attribution remains unvalidated. For point TDA first isolate support-view benefit from single-view cues ([prior audit](research/stage1-results.md)).

**Research review, 2026-12-26.** The [published VGGT-Ω objective, §3.2 and Appendix A](https://arxiv.org/html/2605.15195v1) includes cosine matching of positive and negative final-token pairs (coefficient 0.1). The pinned public [track implementation](https://github.com/facebookresearch/vggt-omega/blob/48b23c8ce72c9a8fcf987f0d7f43d8e4870759f6/training/losses/base_loss/consistency.py) compares predicted and true 3D offsets on visible positive tracks ([default weight 5](https://github.com/facebookresearch/vggt-omega/blob/48b23c8ce72c9a8fcf987f0d7f43d8e4870759f6/training/config/default.yaml#L103-L106)). These are distinct objectives. The [pilot loss](omega_pilot/pretrain_model.py#L95-L107) omits both. A paper-inspired matching ablation would not establish the recipe behind any particular checkpoint.

**Frozen layer diagnostic complete, 2026-12-26.** [Results and replay](research/retrieval-results.md), [figure](research/retrieval-28493/layers.svg) and [protocol](research/retrieval-protocol.md). Both seeds missed the comparison with their own initialization. Far retrieval from the 2000-scene models fell from 30.91% at patch projection to 15.74% at final normalization (initial weights 21.78%, texture swap 3.98%). Per-view centering left the gap intact. Individual cross-view attention heads had little texture-specific matching. A motion score remained high with swapped textures, so keep texture controls. No camera TDA claims. After the observability check, consider an equal-token comparison with explicit patch matching supervision and evaluate camera recovery. Trillium only for scratch training after verifying access, allocation and cost.

CPU jobs 28493 at ad0fa4d and 28498 at e4dec46 on def-jacobson completed in 93 and 69 seconds (246,402 weighted). Private runs/retrieval-28493 and runs/retrieval-detail-28498. User FairShare 0.193157 before and after. Queue clear at 03:08 EST. No training, no new GPU time and no reserved data. Cumulative B200 time 661 seconds.

**Frozen Stage 1 complete, 2026-12-26.** [Results and reproduction](research/stage1-results.md) and [protocol](research/stage1-protocol.md). Both 2000-scene states failed the camera criteria. Single-clip travel and turn signs were correct 51.9% and 49.8% of the time. The exploratory matched-pixel control achieved 90.2% and 99.6% on the same rendered images. It exploits simulator-specific color persistence. See the layer diagnostic above for the subsequent correspondence study. Defer camera TDA and scale-up. No access to validation, gallery, ETH3D or drone images.

Jobs 28470 at 1d2f0f9 and 28476 at bf35411 completed on def-jacobson in 125 and 15 single-CPU seconds (212,940 weighted). Private scratch runs/stage1-28470 and runs/stage1-pixels-28476, reproducible archives in research. User FairShare 0.193157 before and after. Queue clear at 02:56 EST. No training and zero additional GPU time. Cumulative 661 B200 seconds.

**Pilot completed before the restriction.** [Results](research/pretrain-results.md) and [design](research/pretrain-protocol.md). Job 28447 at 9beac2e, private runs/pretrain-28447. One B200 for 88 seconds (1,874,400 weighted seconds). Cumulative GPU time 661 B200 seconds. Queue clear, FairShare 0.195364. More scenes reduced development point error 21.6% at fixed tokens. Both 2000-scene runs failed the camera screen. Frozen audit 28451 at 593c50b completed on one CPU in 24 seconds (36,504 weighted). Private runs/pretrain-audit-28451 and per-clip archive linked in results. The larger data arm predicts mean motion 0.193° versus true 4.152°. Repeating each image four times only weakly degrades depth. The Stage 1 sections above cover the subsequent motion tests. No camera TDA claims. No gallery, validation or drone predictions.

**Standing user preference, 2026-12-25.** Use shared compute sparingly. Start the next step with offline analysis and CPU tests of balanced assignments. Reuse cached inputs when available. Use the fair-share accounting notes below to plan and track any necessary GPU work. The historical 20,000-hour estimate is not a spending target.

**End-to-end pretraining takes priority, 2026-12-26.** User clarified the aim is to train a small geometry model for TDA. [Design](research/pretrain-protocol.md). Job 28445 at ce5a810 completed in 19 CPU seconds (28,899 weighted). Private runs/pretrain-data-28445 contains 2000 train, 128 score and 128 sealed validation clips. CPU math, optimizer restore and token budget tests passed. Preflight user FairShare 0.195364. Trillium GPU was reachable from tlogin03. Its ED25519 fingerprint matched the [Alliance list](https://docs.alliancecan.ca/wiki/SSH_host_keys#Trillium) using a temporary known_hosts file. BatchMode SSH refused authentication (keyboard-interactive,hostbased). No credentials, persistent SSH files or remote data changed. Account, quotas and storage there remain unverified. Use def-jacobson for allowed Tidewater work only.

**Stage 3B started, 2026-12-26.** Per user, prioritize images newly captured after checkpoint publication. [Protocol](research/drone-protocol.md) and [manifest](research/drone-manifest.json). Private scratch datasets/probe/october. All 416 EXIF dates matched the cards and filename dates. Job 28440 (05f78b8) prepared all 104 calibrated clips and seal.json in runs/drone-prepare-28440. 71 CPU seconds at 1521 = 107,991 weighted seconds. No GPU, cumulative 573 B200 seconds. The user's new direction supersedes frozen extraction. Leave all real sites unused pending a locked transfer test. No change to ETH3D or gallery reserves.

**Stage 3A complete, 2026-12-26.** [Results and reproduction](research/dose-results.md) and [protocol](research/dose-protocol.md). Fine-tuning from the mature projection tests local sensitivity. It cannot establish convergence on the original training objective. Actual 100× smaller AdamW rate helped the three-scene mean slightly but still hurt courtyard in 736/736 runs. Four-view SLAM improved. At 1% of a common first-step length, raw minibatch descent helped synthetic mean and all three DSLR scenes in 496/512 balanced-random comparisons versus zero for first-step AdamW scaling. Effects tiny and exploratory. Do not select an optimizer or policy here. Next design a trajectory with early, middle and late saved optimizer states on disjoint real development scenes. Keep the frozen model as reference. No gallery or reserve access.

CPU jobs 28430 (87f9a32) and 28432 (606b967) completed on def-jacobson in 60 and seven seconds, total 101,907 weighted seconds before decay. No GPU, cumulative B200 time 573 seconds. User FairShare read 0.195364 at checks. Scratch runs/dose-28430/replay and runs/direction-28432/replay. Archives in research allow offline replication.

**Real reference completed, 2026-12-26.** [Results](research/eth3d-results.md), [scope amendment](research/eth3d-protocol.md) and [replay](research/eth3d-replay.md). Per user, only courtyard, office and pipes are development references. The cache contains input files for 13 scenes, but the remaining ten have no predictions and stay reserved. Future runs default to the three scenes. Do not tune on the reserve or report full ETH3D results. All 736 heads improved synthetic development angles but every one worsened each real scene. Frozen rotation 1.323°, random matched 2.478°. The raw label identity check revealed 0.029–0.081° apparent mean errors. The orthogonalized angle check confirmed the degradation. Keep frozen as reference. Next isolate frame count and head drift on development data, without opening the gallery or more ETH3D scenes.

Jobs 28415 (4eeacef) and 28417 (8afa964) succeeded on def-jacobson. CPU 93 seconds, B200 62 seconds, combined 1,462,053 weighted seconds before decay. Cumulative project GPU time 573 B200-seconds. User FairShare 0.195364 at preflight and after. Queue clear 01:37 EST. Private scratch datasets/eth3d-omega, runs/eth3d-prepare-28415 and runs/eth3d-extract-28417. Preprocessing balanced 416 and max_size 512 both give 336 × 512 here. Use the isolated torchvision wheel in the dataset's extra folder. A fixture caught a fixed-size metric array after adding the fifth column, now tested. The first calibration recheck launched from the dataset directory and could not source scripts/cluster-env.sh. Start from the repo root.

**Gallery test fixture ready, 2026-12-26.** [Design, calibration and reproduction](research/gallery.md). Preview seed 41000 only. Scratch runs/gallery-preview-41000 stores condition 14 with camera calibration, depth, RGB and instance IDs. Eight held-out seeds 41100–41107, 16 paired conditions each. No model evaluation, scoring or tuning on those layouts. Next estimate matched policy utility on development data only, including the simple activation and geometry controls. Freeze the policy, budget and decision rule before exposing any gallery test outcomes. Do not schedule GPU work for scene design.

**Paired validation completed, 2026-12-26.** [Results](research/specificity-results.md) and [protocol](research/specificity-protocol.md). On 32 paired scenes new to attribution, activation and gradient cosine, TRAK and trajectory passed both recipient controls. Diagonal SOURCE passed the scene test despite negative absolute targeted effect. No case for deployment. The camera bundle changes yaw, travel and visibility together. The user requested a dedicated test scene. Isolate travel and yaw in the upcoming gallery, keeping it out of tuning.

Job 28405 at bda11e5 on def-jacobson completed 3,968 deletion replays plus intact runs on 16 new evaluation orders. Private scratch runs/specificity-28405/replay. One CPU × 139 seconds at 1521 = 211,419 weighted seconds before decay. Zero GPUs. FairShare 0.195364 after completion and queue clear at 00:54 EST. Cumulative GPU time 511 B200-seconds.

**Stage 2.5 completed, 2026-12-26.** [Results](research/benchmark-results.md), [protocol with amendment](research/benchmark-protocol.md) and [offline checks](research/benchmark-replay.md). Compare methods as peers per user clarification. Wang et al. ASTRA-IF is one method among 11, plus one damping check. CG is a separate solver. Trajectory led random-deletion LDS (0.489) and projected TRAK led mean targeted QLD (+1.087 × 10⁻⁶). Neither demonstrated a clear advantage on both over cosine. No change to the selection decision. After observing concentrated choices we checked query-centered effects. This is exploratory. Next check matching coverage and precision offline for own-query versus other-query removal, matching training scenes and baseline exposure, before designing a fresh panel.

Jobs 28401 (f58b282) and 28403 (5fbeb9d) completed on def-jacobson, 37 + 16 CPU seconds at billing 1521, 80,613 weighted seconds before decay. Zero GPUs. Total project GPU time remains 511 B200-seconds. FairShare read 0.195364 during both jobs and after completion. Queue clear at 00:42 EST. Full scores in private scratch runs/benchmark-{28401,28403}/replay. The second pass scored ASTRA alone and verified its first iterate against the first job's EK-FAC. The first offline report attempted to compare LDS with a random control that has QLD only. Corrected the comparison and regenerated the report without new jobs.

**Current direction, 2026-12-25.** The user wants published LLM attribution procedures as reference points and autonomous progress without routine confirmations. Start with [results and reproduction](research/tda-results.md), the [locked benchmark](research/tda-protocol.md) and [replication](research/tda-repeat.md). Deferred the mixed-training proposal before any run. Verified published GPT-2 LDS and QLD against public measurement files in scratch datasets/bergson-a9917de8. The VGGT-Ω trajectory ranking failed transfer to all five alternative orders. Do not scale up or use it for data selection.

**Stage 2 diagnosis complete, 2026-12-26.** Read [findings](research/order-results.md) and [replay guide](research/order-replay.md). Early-only removal recovered 86.0% of the schedule-dependent change. Freezing the intact AdamW denominator increased mean cross-order agreement from 0.085 to 0.964. This intervention changes the deletion dynamics. It is a diagnostic, never evidence that a frozen denominator improves model quality. Use the remaining five schedules as a shared panel, keeping scoring order 42 separate. The completed transfer screen still failed.

**Order-averaged comparison completed, 2026-12-26.** [Locked protocol](research/ensemble-protocol.md) and [results](research/ensemble-results.md). 16 independent scoring schedules, 16 evaluation schedules and 100 new triples. Trajectory LDS improved from 0.235 to 0.489. Gradient cosine reached 0.450. Paired comparisons do not resolve a winner. The two scoring halves shared 15/150 top trajectory selections versus 150/150 for cosine. Keep cosine as the reference and do not deploy either ranking.

**Exploratory follow-up complete.** [Within-count ranks](research/ensemble-28398/geometry.json) were 0.515 versus 0.389 after grouping by the number of wide tuples removed. Both fell with shifted queries. The between-method schedule interval crossed zero. The primary verdict stands. Next design a matched top-removal test on fresh data controlling training scene and baseline exposure. Check precision, reference protocol and scoring cost before allocating compute.

Job 28396 stopped during numerical checks. Job 28398 (951c1e5) passed with the same schedules and tolerances after reducing the finite-difference step. See the [replay guide](research/ensemble-replay.md). Private scratch runs/ensemble-28398/replay. Both jobs together used 126 CPU-seconds or 191,646 weighted seconds before decay, no GPU. Cumulative project GPU time remains 511 B200-seconds. FairShare read 0.199779 at both snapshots. The queue was clear at 00:24 EST.

**Motion study complete.** [Results and reproduction](research/motion-results.md) and [protocol](research/motion-protocol.md). GPU extraction 1613ce4, job 28374, CPU replay f471a1a. Matching the scoring direction saved a corrected 0.000565° across synthetic pools (8/8 positive). The corrected real control split 4/8 on one clip. The post hoc camera swap favored the evaluation path in all six redirected pools. Restrict interpretation to four AdamW steps on the final rotation layer.

**Mixed camera results, 2026-12-25.** [Protocol](research/mixture-protocol.md) 5689282, CPU code bcae6c8, scratch runs/mixture.72wVb32q. Exact weights beat equal weighting in all six pools. Gain 0.00006252° missed the 0.0001° threshold. Four partner scenes passed the exploratory budget screen. No GPU jobs submitted. The user prefers autonomous continuation without routine confirmations.

**Reversal complete.** [Protocol](research/reciprocal-protocol.md), code cd54806, same scratch folder under reverse. Off-path assignment gaps exceeded on-path gaps for both training directions in five of six pools. Training scenes with both paths proved competitive as scoring sources. Frozen comparisons indicated positive average change on both paths in every pool.


**Previous baseline study.** See the [results](research/regime-results.md) and [protocol](research/regime-protocol.md). Job 28370 ran from ea7de73. All eight fresh pools passed feature verification. The [replay guide](research/regime-replay.md) uses private scratch runs/regimes-28370. Never commit model features, projection weights or credentials.

Matching saved 0.000022° over always-wide, with wins in 3/8 pools (sign p = 0.727). No directional recommendation. The training-only rule had the lowest average excess error. Equal-budget results are exploratory. Training target gradients were nearly parallel (mean pairwise cosine 0.99906). Limit claims to the last rotation layer.

**Earlier balanced experiment.** See [results](research/balanced-results.md). Scratch runs/balanced-28355 is retained for development. Its exploratory cross-over motivated the latest study.

**Earlier pilot complete.** Start with the [results and limitations](research/pilot-results.md), [locked protocol](research/pilot-protocol.md) and [reproduction guide](research/reproduce.md). User-selected model is VGGT-Ω. The [review](research/literature-review.md) and [original proposal](research/experiment-plan.md) are background. The earlier 20,000 B200-hour estimate was provisional.

Job 28347 completed from 4bffa4f. Fresh AdamW rotation dot agreement was 7/8 versus 1/8 initially. Depth cosine fell from 8/8 to 2/8. Fresh SGD dot agreement was 8/8 on both metrics. Gradient norm matched all eight SGD rotation directions. All completed runs replayed exactly. The [records](research/runs) support analysis without a GPU. Scratch retains inputs, logs and run directories. No pilot jobs remain active.

**Previous milestone, now completed.** The original plan was to design paired assignments with exactly two wide scenes per four-scene batch in both arms and the same scene order. Unit-test balance and complement symmetry. On fresh SGD masks a simple wide-count rule already predicted all seven non-tied rotation signs. Quantify incremental benefit over gradient magnitude and geometry, then check calibrated real imagery. Keep the observed pilot separate from any confirmatory data. DINOv3 access is only relevant to independent initialization.

## Cluster observations

- Clone at `/project/def-jacobson/harryscz/3d-data-scaling`. Initial checkout had an unborn main branch and an origin remote.
- Login host observed as tlogin03. Environment reports Killarney, Slurm association reports tidewater. User harryscz has the **def-jacobson** association. Use that account even if datasets use another project's storage.
- Source `scripts/cluster-env.sh` in Bash. Private work root is `/scratch/harryscz/3d-data-scaling`. Subdirectories include datasets, cache, logs, runs and papers. Scratch quota reported by the user was 2048 GiB. Use scratch first. Fallback storage is `/project/temposparse4d-jacobson` (user reported 10 TiB project quota). Recheck free space and write access before using shared space. Keep irreplaceable manifests out of temporary storage.
- Slurm rejects requests from /home. A dry run from the clone succeeded with the command below. Observed B200 partition wall limits were b200_b1 8 hours, b200_b2 3 days, b200_b3 7 days, b200_b4 14 days and interac 3 hours. These observations do not guarantee capacity, queue time or actual execution.
- Login Python was 3.11.4, without huggingface_hub in the base interpreter. Record modules, pinned dependencies, CUDA and PyTorch versions when building the environment. No site defaults were changed.

```bash
cd /project/def-jacobson/harryscz/3d-data-scaling
source scripts/cluster-env.sh
sbatch --test-only --account=def-jacobson --gres=gpu:b200:1 \
  --cpus-per-task=2 --mem=8G --time=00:05:00 --wrap='true'
```

## Private authentication and verified access

The existing Hugging Face file is `~/.cache/huggingface/token`, owner-only mode 0600. The user can replace its single token line privately if rotating credentials. No additional file is needed. Use [standard Hub credential discovery](https://huggingface.co/docs/huggingface_hub/main/en/package_reference/environment_variables). The environment script moves bulk caches and leaves the credential location alone. Never print token values or signed download URLs.

An authenticated identity request returned 200. These checks used metadata and HEAD requests on the login node. A redirect indicates permission to attempt a file download at check time. At preflight no file contents were checked. The Ω checkpoint was subsequently downloaded and verified as recorded below. The UCo3D data were not downloaded.

| Resource | Revision and evidence | Consequence |
| --- | --- | --- |
| [VGGT-Ω reference](https://huggingface.co/facebook/VGGT-Omega/blob/1041e80fc0e911235d3426b0a3d9a81075111a53/vggt_omega_1b_416_reproduce.pt) | `1041e80fc0e911235d3426b0a3d9a81075111a53`, HEAD 302, 4,576,703,488 bytes | Use 416 resolution for the initial reference. |
| [UCo3D annotations](https://huggingface.co/datasets/facebook/uco3d/tree/56f6662a6aada86f8da7a6087330ba46e7e48dd3/vggt_omega_anno) | `56f6662a6aada86f8da7a6087330ba46e7e48dd3`, 228 matching paths, 00.tar HEAD 302, 47,183,534,080 bytes | Inspect shard indexes and match source RGB first. Avoid a bulk mirror. |
| [DINOv3 ViT-L/16](https://huggingface.co/facebook/dinov3-vitl16-pretrain-lvd1689m) | `ea8dc2863c51be0a264bab82070e3e8836b02d51`, model.safetensors HEAD 403 GatedRepo | Independent initialization may require user access approval. Check the upstream checkpoint format and conversion separately. The Ω checkpoint pilot can proceed. |

## Upstream source audit

These are pinned source inspections, not training reproductions. Keep upstream source separate from local wrappers and record any patches.

- [VGGT-Ω training](https://github.com/facebookresearch/vggt-omega/blob/48b23c8ce72c9a8fcf987f0d7f43d8e4870759f6/training/README.md) is the primary implementation. Its released training cleanup was checked over a few steps. The [config](https://github.com/facebookresearch/vggt-omega/blob/48b23c8ce72c9a8fcf987f0d7f43d8e4870759f6/training/config/default.yaml) uses AdamW, a multitask loss and synthetic-specific terms. Save a resolved config per run. Use a fresh checkpoint directory per intervention because auto-resume takes priority over initialization.
- The [Ω loader](https://github.com/facebookresearch/vggt-omega/blob/48b23c8ce72c9a8fcf987f0d7f43d8e4870759f6/training/data/datasets/unified.py) can sample frames within a scene. Persist realized IDs including order, reference, augmentation and valid masks. Use camera-from-world OpenCV poses, aligned optical-axis z depth and consistent translations. The [released scene lists](https://github.com/facebookresearch/vggt-omega/tree/48b23c8ce72c9a8fcf987f0d7f43d8e4870759f6/training/valid_seqs) cover DL3DV, EDEN, Hypersim, MegaSynth, Mid-Air, MVS-Synth, SAIL-VOS and UCo3D. These are IDs. Each corresponding data source still needs checking.
- [Original VGGT](https://github.com/facebookresearch/vggt/blob/a288dd0f14786c93483e45524328726ab7b1b4ce/training/README.md#L55) freezes the aggregator in its default fine-tuning configuration. [π³](https://github.com/yyfz/Pi3/blob/a65e87ee9fb84ee4fd7a15ff8d8a26d16119da99/README.md#L54) points to a separate training branch. Neither is the current experiment target.
- [MapAnything](https://github.com/facebookresearch/map-anything/blob/b9e220cd778b8559e8a868a553bc6890e684ae94/mapanything/datasets/wai/blendedmvs.py#L76) is a sampling reference. Its BlendedMVS loader consumes a co-visibility map. Compare sampling policies inside Ω with the same tensors and budgets.
- [dattri TracIn](https://github.com/TRAIS-Lab/dattri/blob/ef50a35e6cdfa358ca104b7655ef15dcb9650afe/dattri/algorithm/tracin.py#L63-L64) separates target and loss gradients. Test a single query and tuple manually before vectorization. [TRAK](https://github.com/MadryLab/trak/blob/35f8446f05342f116b798fcd918a0718cac0d597/trak/modelout_functions.py#L26-L83) requires explicit output and output-to-loss derivative definitions. Verify dense loss reduction before trusting a projected score.

## Experimental design check

Run `python3 scripts/sign_power.py` for the secondary sign test. Eight independent non-tied pairs have only 10.0% power at 75% true sign agreement. Use them for debugging and noise estimation. See the [assumptions and decision criteria](research/experiment-plan.md) before proposing a larger study. No model was run for this calculation.

## 2026-12-25 · Pilot execution history

The user authorized the first controlled experiment. Use synthetic scenes rendered from known camera poses, with paired four-view inputs. Cache inputs to the official camera and dense final projections, then verify replay against the full model before fitting those projections. All other Ω parameters remain frozen. This is a local adaptation experiment. The one-B200, four-CPU, 48 GiB, 20-minute Slurm dry run succeeded from the project clone. Check the latest entries before resuming.

The [pilot protocol](research/pilot-protocol.md) is locked before observing model outputs. Private scratch now contains upstream/vggt-omega-48b23c8ce72c9a8fcf987f0d7f43d8e4870759f6, checkpoints/vggt_omega_1b_416_reproduce.pt (verified SHA-256 e900833330eb0e570e10543e6108d0dd704fa7c8dbc32738a645987875298896) and venv. Load python/3.11.5 and cuda/12.9 before activation. Input data are generated deterministically in memory. The clustered environment uses torch 2.10.0, numpy 1.26.4, Pillow 12.3.0, einops 0.8.2 and safetensors 0.8.0 from local wheels.

- Submitted job 28339 on def-jacobson from revision 7c11f8f. Check scratch logs/pilot-28339.log and runs/pilot-28339/complete.json before interpreting or resubmitting.

Job 28339 stopped at the first exact arm replay assertion after 40 verified forward passes and pre-scoring. No arm outcomes used. First attempt did not log numerical differences. Retry with deterministic PyTorch and cuDNN, cuBLAS workspace configuration and explicit max-error logging, preserving the exact equality gate, data, optimizer and assignments.

- Submitted job 28342 on def-jacobson from revision f62f73c. Check scratch logs/pilot-28342.log and runs/pilot-28342/complete.json before interpreting or resubmitting.

Job 28342 completed from f62f73c. Duplicate losses and metrics matched exactly with deterministic settings. Across eight contrasts, raw gradients predicted scoring rotation 1/8, depth 5/8. Depth cosine agreement of 8/8 was exploratory. See the frozen follow-up in the protocol. The next job uses separate /adamw and /sgd output subdirectories for a fresh-scene check, sharing one cached backbone pass.

- Submitted job 28347 on def-jacobson from revision 4bffa4f. Check scratch logs/pilot-28347.log and runs/pilot-28347/{adamw,sgd}/complete.json before interpreting or resubmitting.

## Fair-share accounting · 2026-12-25 21:46 EST

Live Tidewater config showed PriorityDecayHalfLife=4-00:00:00, PriorityCalcPeriod=00:05:00, PriorityUsageResetPeriod=NONE, PriorityFlags=CALCULATE_RUNNING,MAX_TRES. All four B200 partitions and interac listed TRESBillingWeights=cpu=1521.43,mem=82.72G,gres/gpu=21300. For these jobs the GPU dominated the weighted allocation. Check AllocTRES.billing in sacct for actual jobs. Job usage before decay is billing × elapsed seconds. Queued time does not count.

Jobs 28339, 28342 and 28347 together incurred 21,300 × 179 = 3,812,700 weighted seconds before decay, or 0.04972 B200-hours. At the snapshot, sshare reported RawUsage=3809034 for both the account and user, user FairShare=0.231788 and account LevelFS=0.484894. No before-run factor was recorded. FairShare is a relative rank, not a remaining allowance. An ended job's usage contribution decays by 50% every four days. The rank also depends on other users and accounts. No fixed queue recovery time follows from the half-life.

Recheck with `sshare -l -A def-jacobson -u "$USER"`, `scontrol show config | grep Priority`, `scontrol show partition b200_b1` and `sacct -X -j JOBID -o JobID,ElapsedRaw,AllocTRES%130`. Capture a timestamped pre-run snapshot before scaling up. See Slurm's [Fair Tree](https://slurm.schedmd.com/fair_tree.html), [sshare](https://slurm.schedmd.com/sshare.html) and [TRES billing](https://slurm.schedmd.com/tres.html) documentation.

## Balanced experiment · 2026-12-25

The offline audit found exactly two complementary arms balanced in every batch across the three archived conditions. No saved features supported new assignments. CPU design and gradient tests passed. [Protocol](research/balanced-protocol.md) freezes evaluation before new observations. One five-minute maximum B200 job is planned to extract 160 camera feature sets and compare projection updates. At 22:03 Toronto time the user FairShare was 0.231788, RawUsage 3802166.

Submitted 28355 from 120bf76. See scratch logs/balanced-28355.log and runs/balanced-28355 before considering any rerun.

Job 28355 finished successfully. Immediately before submission RawUsage was 3799879. After completion it was 6163653. User FairShare read 0.231788 at both snapshots. The scheduler charged 21300 × 111 = 2364300 weighted seconds before decay. Cumulative project wall allocation including the failed pilot is 290 B200-seconds. No repeat GPU job needed. The CPU-only replays, cross-query controls and float64 checks are linked from the results.

## Prospective scoring study · 2026-12-25

[Locked protocol](research/regime-protocol.md). Fresh pools 10–17 with paired scoring and evaluation observations. 384 archived scores matched exactly. Plan one GPU job to cache features for CPU-only decisions. User FairShare 0.225166 at 22:37 EST, no user jobs running.

Submitted job 28370 from ea7de73. Check scratch logs/regimes-28370.log and runs/regimes-28370 before considering any further allocation.

Job 28370 completed. Slurm measured 126 seconds at billing=21300 (2,683,800 weighted seconds before decay). FairShare read 0.225166 before and 0.221854 after, with RawUsage 6141446 and 8821156 respectively. Rank also changes with other users. Total project allocation is 416 B200-seconds (0.1156 GPU-hours), including the failed pilot. Independent NumPy cost checks and byte-identical CPU replay passed. Post hoc controls used no additional GPU allocation. No current jobs.

## Motion diagnostic · 2026-12-25

Extracted 288 redirected synthetic tuples and eight real windows. Original narrow RGB seed 11100 reproduced exactly. ETH3D archive in scratch datasets/eth3d/cables_2_mono.zip. See [data attribution, license and preprocessing](research/motion-protocol.md) before reuse. Keep the archive, model features and weights private. Reuse scratch runs/regimes-28370, runs/motion-28374 and runs/motion-replay.hi19pjs6. Synthetic input pairs, camera inversions, pose interpolation, anchor hashes, archived forecasts and precision checks passed. One B200 job completed with no retries.

Preflight RawUsage 8810549 and FairShare 0.221854. At 22:55 EST RawUsage was 10833664 and FairShare 0.221854. No jobs left in the user queue. Job 28374 charged 21300 × 95 = 2023500 weighted seconds before decay (0.02639 B200-hours). Cumulative cost including the earlier failed pilot is 511 B200-seconds or 0.14194 GPU-hours. The unchanged rank at this snapshot does not imply zero impact. Scheduler commands need cluster network access. A sandboxed squeue timed out and succeeded with cluster access.

## LLM attribution reference and transfer · 2026-12-25

Job 28378 from 12d502e and job 28380 from f1ccf40 both completed successfully under def-jacobson. One-core CPU requests without --gres passed --test-only and ran in b200_b1. Actual Slurm billing 1521 for 14 + 10 seconds = 36,504 weighted seconds. No new GPU time. Cumulative project GPU time remains 511 B200-seconds. Queue clear after completion. The private scratch runs/tda-28378 and runs/tda-28380 use runs/regimes-28370. Full compact measurements under research/tda and [public reference hashes](research/bergson-reference.json).

LDS on order 42 reached 0.970, fell to 0.056 on order 43 and reached 0.176 after averaging measured changes on orders 44–47 before ranking. Cosine reached 0.360 on that average. The latter is a baseline for further study. Single-trajectory transfer failed its prespecified screens. No real-world or full pretraining claim. [Camera controls](research/mixture-results.md) were completed before this change of direction.

## Order sensitivity · 2026-12-26

The [archived-data audit](research/order-protocol.md) examined actual deletion effects first. The estimated signal share varied from −0.028 to 0.050 under leave-one-order-out sensitivity, so avoid deattenuating LDS or projecting a required sample size. The [batch diagnostics](research/order-followup.md) used frozen initial gradients from runs/regimes-28370. The [finite controls](research/order-intervention.md) reused the exact same five permutations and masks under three different exposure or optimizer interventions. No new seed draws.

Job 28394 from bb34e66 succeeded on def-jacobson with one core, 4 GiB and zero GPUs. Elapsed 23 seconds and billing 1521 give 34,983 weighted seconds before decay. The queue was clear at 00:14 EST. Private scratch runs/order-28394. Project GPU allocation remains 511 B200-seconds. Recompute the archived comparison offline before considering more work.
