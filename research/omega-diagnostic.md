# Frozen VGGT-Ω correspondence and pose diagnostic

26 December 2026. [Numerical results and offline replay](omega-results.md) are available for job 28569. The original protocol follows. The question is whether reliable cameras and directly retrievable correspondence coexist in the released model on the [oracle panel](oracle-protocol.md). No inference about the effect of matching supervision follows from a comparison across models.

## Inputs

Use the [416 reproduction checkpoint](https://huggingface.co/facebook/VGGT-Omega/blob/1041e80fc0e911235d3426b0a3d9a81075111a53/vggt_omega_1b_416_reproduce.pt) SHA-256 e900833330eb0e570e10543e6108d0dd704fa7c8dbc32738a645987875298896 and pinned [upstream aggregator](https://github.com/facebookresearch/vggt-omega/blob/48b23c8ce72c9a8fcf987f0d7f43d8e4870759f6/vggt_omega/models/aggregator.py). Respect the [reproduction settings](https://github.com/facebookresearch/vggt-omega/blob/48b23c8ce72c9a8fcf987f0d7f43d8e4870759f6/reproduction.md). Use the first 16 balanced oracle layouts 760000–760015 for an initial cost-bounded comparison. For each, cross baselines 0.16 and 0.72 with turns +0.035 and −0.145. Add pure rotation at +0.145. These turns mix sign and magnitude. Do not interpret them as a signed intervention. Four views per clip, 80 intact clips, 80 paired controls with the same support geometry but a fresh texture (seed +100000). The anchor is unchanged. Render natively at 416 × 416 in uint8 RGB, rescale to [0,1] and leave normalization to the model. Keep all real-world data and reserves closed.

## Features and measurements

Use strict tensor loading, all parameters frozen, inference mode, standard upstream autocast. Capture DINO patch descriptors and split the concatenated outputs at zero-based cache indices 4, 11, 17 and 23 into the frame and inter-frame halves. Exclude the camera and 16 register tokens. Score the 26 × 26 support grid by cosine similarity. Use the central pixel sample of each 16-pixel anchor patch and the existing 0.5% depth consistency check. Measure top-one, top-five, reciprocal midrank, and top-match distance to the continuous projected pixel in native pixels. Split ties for top-k and average distance across maxima. Include raw RGB cosine. Report all visible centers, and at least 50% patch support with displacement at least one native patch or one eighth of image width. The last criterion matches the pilot's normalized shift. Candidate counts and chance rates differ between resolutions. Do not equate absolute accuracy across them.

Primary descriptor comparison is intact minus texture-swapped top-one accuracy in the final inter-frame tokens for displacements ≥52 pixels. Decode predicted camera-from-world poses relative to the predicted anchor. Report rotation versus identity and signed translation direction on moving clips. Count undefined moving directions as failures. Report the fraction with rotation ≤2° and direction ≤15° for mixed motion and rotation ≤2° alone for pure rotation. Pair by layout and use 5000 bootstrap draws stratified by travel axis (seed 750901). No tuning against this panel.

## Reproduction boundary

Run scripts/omega-prepare.sbatch on def-jacobson after test-only. It checks the actual checkpoint hash, tensor names and shapes, executes the model with storage-free meta tensors, and computes RGB baselines and reprojection labels on CPU. Each file is sealed for later use. This preflight cannot validate numerical behavior on the B200. Before any future GPU submission check current fair share, idle jobs, environment and cache hashes. One B200 estimated 0.02–0.04 GPU-hours based on previous extraction jobs, three minutes maximum. No automatic GPU submission.

## Preparation completed 26 December 2026

Job 28531 at b988dee completed in 48 CPU seconds on def-jacobson. The file hash, strict tensor keys and shapes passed for 1,143,814,185 parameters. The storage-free forward pass returned nine sets of 676 patch descriptors per view and the expected pose shape. Move the module to meta after construction for this check because normalization buffers start on CPU.

The [archived design](omega-prepare-28531/design.json) pins the native files in private scratch `runs/omega-prepare-28531`. All 80 intact clips and their texture controls passed cache verification. The [RGB measurements](omega-prepare-28531/controls.npz) contain counts and sums per clip. There are 133,312 visible queries, 100,280 meeting the coverage and one-patch shift criteria, and 38,400 meeting coverage and the 52-pixel shift criterion.

| RGB only, shift ≥52 px | Top one | Top five | Mean reciprocal rank | Mean pixel error |
|---|---:|---:|---:|---:|
| Intact | 43.17% | 58.15% | 0.505 | 107.24 |
| Swapped support textures | 0.46% | 1.77% | 0.018 | 178.64 |

Averages weight layouts equally after pooling their queries. This checks the texture intervention. The CPU preflight used no numerical VGGT-Ω predictions.

The [frozen runner](../omega_pilot/omega_frozen.py) verifies the archived manifest, file hashes and checkpoint before inference. Use the [batch script](../scripts/omega-frozen.sbatch) from a clean checkout. To validate resources without a submission, run the following from the project root.

```bash
source scripts/cluster-env.sh
sbatch --test-only --account=def-jacobson --output="$GEOMETRY_ROOT/logs/omega-frozen-%j.log" scripts/omega-frozen.sbatch 28531
```

Each inference job writes per-clip totals, counts and pose errors to `runs/omega-frozen-<job>/diagnostic.npz`, plus `summary.json` and provenance. The three-minute cap limits exposure to 0.05 B200-hours. Verify the primary paired gap and the mixed-motion and pure-rotation results separately. If camera accuracy is strong despite weak retrieval, reconsider top-one matching as a proxy for camera learning. If the model fails on this renderer, investigate domain and calibration before drawing conclusions about the pilot.
