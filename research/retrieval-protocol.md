# Stage 1 follow-up • Where does correspondence survive?

26 December 2026. Locked before checkpoint inference. [Prior motion failure](stage1-results.md) and [correspondence background](literature-review.md). Do the trained patch features or attention maps identify which support patch sees the same part of the scene? Is any signal also present in the camera tokens? This is exploratory on the existing 32 synthetic development layouts. No fitting, updates, new layouts or final validation. No camera attribution decisions from an isolated high layer score.

## Ground truth and controls

Replay the exact 1024 clips from [Stage 1](stage1-protocol.md), checking the scene manifest, visibility and earlier rotation outputs. Each anchor patch has 64 pixels. Unproject them with the dense depth and project into each support. Exclude an anchor sample if its depth is invalid, it is out of frame or the support depth disagrees by more than the existing 0.5% relative tolerance. The target patch contains the projected central sample at zero-based offset (4,4). It must be visible. Compute how many anchor pixels are visible in this same target cell.

Primary queries move at least eight pixels and at least 32 of the 64 pixels agree with the target patch. Also report cleaner projections under four and from four to under eight pixels, all visible centers, and the less consistent centers below 32 votes separately. This last group includes patch boundaries and partial occlusions. Quantization to eight-pixel patches makes same-location matching unusually strong for small shifts.

Rank all 64 support patches, split top-one credit across exact ties and average within each layout before averaging layouts. Compare with uniform guessing (1/64), the same grid cell, flattened RGB cosine with RGB scaled to [−1,1], and votes from identical colors unique in both images as a renderer-specific positive control. For the negative control swap the support texture with its alternate draw before inference. Preserve the anchor, geometry and within-support consistency. This also changes the observations given to every attention block.

## Frozen measurements

Use job 28447's final 200 and 2000-scene models at both seeds, and each shared initialization once. Check all six weight hashes. Compute cosine similarity at the patch projection, after adding position, after each local and cross-view block and at the final normalization. The fourth cross block updates only special tokens. Separately extract the first three cross blocks' actual query-key logits, condition each head on the selected support's patches and average its probabilities across heads. This readout tests the location preferred within one support and does not quantify total attention mass. Confirm hooks leave outputs unchanged.

Primary screen for robust learned matching at the final normalized features requires the 2000-scene models to exceed chance, their own initialization and the mismatched-texture condition on the far queries in both seeds. Require the lower end of each paired 95% scene bootstrap interval to be positive. Use 5000 draws stratified by axis with seed 750901. Secondary layer profiles and smaller models are descriptive. Report all layers and avoid selecting the highest result as the primary endpoint.

As a secondary test, average the inferred anchor minus support patch coordinates over **all** anchor patches, without visibility or target labels, and project the flow onto the known path after prediction. Compare paired ordering under travel or turn reversal. The two motions can induce similar image shifts. This tests direction sensitivity, not a calibrated camera solution.

For every block's camera token take the signed path projection of support minus anchor, then the mean contrast between opposite signs per scene. Test whether this contrast has positive dot product with the average of the remaining same-axis scenes, with half credit for zero. This is a descriptive leave-one-layout-out direction check. The 32 votes share reference sets. Check final token agreement against the previous measurements. A weak score can reflect the limits of this readout. It cannot establish absence of information or causality.

Run scripts/retrieval.sbatch with --account=def-jacobson after test-only, one CPU, 4 GB, seven minutes maximum. Retain compact sufficient statistics and metadata. No training or GPU use.

## Exploratory check after the primary result

Final cosine retrieval fell below initialization. Attention scores averaged across heads were close to chance. On the same two initial and two 2000-scene checkpoints, repeat retrieval after subtracting the spatial mean of each view's patch features at each layer before cosine normalization. This removes a common feature offset that can dominate cosine similarity. Separately inspect all four heads of each of the three cross-view patch blocks with the original softmax and the same appearance swap. Centering applies only to the diagnostic descriptors. No changes to the forward pass. Report the full head range and all head results, with no post hoc change to the primary decision. Use scripts/retrieval-detail.sbatch on one CPU.
