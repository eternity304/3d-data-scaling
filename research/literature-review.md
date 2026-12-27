# Which views teach transferable geometry?

Focused review • 25 December 2026 • [BibTeX](../references/bibliography.bib) • [Implementation notes](../HANDOFF.md)

## Recommendation

Use **VGGT-Ω**. Hold the training scenes and image budget fixed. For each scene, choose between two sets of views that share an anchor. Ask whether a score computed before a training intervention predicts the resulting change in pose and depth errors on other scenes. Include a strong co-visibility sampler and cheap geometric features in the comparison.

This question separates the value of a *scene* from the value of *how we observe it*. For example, a second set of views of the same room may improve translation estimates by adding parallax, or make matching unreliable because common surfaces disappear. Counting rooms cannot distinguish those outcomes. The direction and size of the effect are empirical questions.

Three claims need separate evidence.

| Claim | Evidence needed | What would weaken it |
| --- | --- | --- |
| A score measures influence | Predictions agree with independent retraining interventions on held-out subset draws. | Seed noise explains the apparent ranking or shuffled scores do equally well. |
| A geometric property explains utility | Matched substitutions change performance when the property changes, controlling for scene, visibility and annotation quality where feasible. | Effects vanish after controlling for valid depth coverage or source. |
| The finding improves pretraining | A rule fixed on development scenes transfers to fresh training scenes and beats cheap selectors at matched cost. | Gains depend on reusing the scoring queries, extra updates or an expensive discovery run. |

A negative result on one claim does not settle the others. A simple geometry sampler could improve learning even if gradients are poor predictors.

## 1. What can we attribute reliably?

| Approach | What its evidence supports | Implication for this project |
| --- | --- | --- |
| [Koh & Liang](https://arxiv.org/abs/1703.04730) and [Basu et al.](https://arxiv.org/abs/2006.14651) | Classical influence estimates a local response to training weight changes. Deep-network estimates can depend strongly on architecture, regularization and the query. | Reserve curvature approximations for a small comparison. A local weight derivative does not guarantee the effect of dropping half a dataset. |
| [TracIn](https://arxiv.org/abs/2002.08484) and [Deng et al.](https://arxiv.org/abs/2605.18814) | Gradient agreement at saved checkpoints provides a tractable estimate. Recent trajectory work finds substantial error from optimizer mismatch. | Start with checkpoint gradient dot products and cosine similarity. Ω uses AdamW. Preserve optimizer states and learning rates for an optimizer-aware comparison. A dot product alone cannot reproduce the AdamW update. |
| [Datamodels](https://arxiv.org/abs/2202.00622) and [TRAK](https://arxiv.org/abs/2303.14186) | Subset retraining gives a direct prediction task. TRAK uses projected gradient features and an ensemble to make attribution tractable. | Evaluate on unseen subset draws. Treat a single projected dot product as its own baseline. A TRAK implementation also needs an explicit scalar output, derivative and normalizing operator. |
| [VIF](https://arxiv.org/abs/2412.01335) | Some losses couple examples, so their influence cannot be represented by deleting an independent loss term. | A tuple can contain interacting views while remaining independent of other tuples. Audit batch-wide reductions and shared normalization before choosing the unit. |
| [Vary et al.](https://arxiv.org/abs/2611.19451) | Finite subsets, retraining seeds and attribution ensembles affect estimated correlations. | Repeat a pilot subset of runs to measure seed noise. Choose replication from observed variance. Their benchmark-specific sample counts cannot determine ours. |

The linear datamodeling score (LDS) already uses Spearman correlation. For each held-out query, rank the predicted sums of included training scores against the observed seed-averaged outputs across subset retrainings, then average per-query correlations. Report pose and depth separately. Correlating a single aggregate metric across subsets is a useful additional diagnostic with a different aggregation order. See [TRAK, Definition 2.3 and Appendix](https://proceedings.mlr.press/v202/park23c/park23c.pdf).

## 2. What has already been done in dense vision and 3D?

- [Torda et al.](https://iris.uniroma1.it/retrieve/7af5f06f-ed8d-4422-a394-fa4c8ce79c14/Torda_Tracin_2023.pdf) extend TracIn to segmentation with class-specific influence relationships. This is precedent for a matrix of training and query objectives. For Ω, compare a training tuple's full multitask gradient with each query loss separately, then ablate the individual training terms.
- [PruNeRF](https://arxiv.org/abs/2406.00798) is a particularly close precedent. It uses pixel self-influence, depth reprojection and segmentation to suppress distractors while fitting a scene. Our target is the effect of changing training views on *other* scenes. Include loss and gradient magnitude to test whether we are simply detecting bad supervision.
- [Wang et al.](https://arxiv.org/abs/2306.09345) evaluate generative attribution with controlled exemplar customization. The analogous positive control is to deliberately repeat selected tuples in short updates, then check whether a method detects the intervention. Success there is only a pipeline sanity check.
- [DUSt3R](https://arxiv.org/abs/2312.14132), [MASt3R](https://arxiv.org/abs/2406.09756) and [VGGT](https://arxiv.org/abs/2503.11651) connect dense 3D prediction, matching and camera inference. A shared representation can affect all of them. Measure the joint effect on pose and depth, including trade-offs. Head-specific scores cannot by themselves identify an isolated triangulation mechanism.

### Source membership and exposure

[Liu et al., UnCommon Objects in 3D](https://arxiv.org/abs/2501.07574) describe object-centric video captures with reconstructed geometry. The camera can move around an object while keeping it near the image center. This makes the collection useful for measuring how rotation and translation combine. Our [four-scene audit](motion-audit.md) verifies a small set of identities against the VGGT-Ω release and measures motion on the reannotated frames. Claims about particular training updates require the sampled frame IDs and transformations from the run.

### Unit of attribution

Use a recorded configuration containing dataset version, scene, ordered frame IDs, reference view, crop and resize transforms, updated intrinsics, camera convention, masks and augmentation seed. Log repeated exposures separately. One scene index can yield different views each time the loader runs. Replaying those indices alone would silently change the intervention.

For an initial gradient score use the inner product between the full training loss gradient for one tuple and the gradient of a scalar pose or depth loss for one query, summed over checkpoints with learning-rate weights. Positive alignment predicts a decrease in query loss under a small SGD step. Use negative loss as the higher-is-better readout. Average over valid pixels within a view, document how views are weighted, and flag all-invalid inputs. Report the actual training reduction as well if it differs. Compare shared aggregator layers and heads on the same tuples.

## 3. How strong are existing geometric curation methods?

**VGGT-Ω already filters geometry.** The [paper](https://arxiv.org/abs/2605.15195) describes scaling and data preparation. Its [released filter](https://github.com/facebookresearch/vggt-omega/blob/48b23c8ce72c9a8fcf987f0d7f43d8e4870759f6/training/curation/README.md) computes 38 features, fits six classifiers on user-supplied binary labels and rejects sequences when at least two vote to reject. This is a sequence-level quality filter. Keep its input population fixed across within-scene substitutions. Without independent labels, report feature-based stratification explicitly and avoid claiming a reproduction of the trained filter.

**[MapAnything](https://arxiv.org/abs/2509.13414) already samples by geometry.** Its [multi-view sampling section](https://arxiv.org/html/2509.13414v1) describes depth and pose reprojection, a 25% co-visibility threshold and a random walk on the connected graph. Reimplement this control within Ω with the same image budget. Record stranded scenes and fallback choices. Recompute overlap after cropping. Compare the actual Ω frame sampler as another control.

**Dataset composition is a separate intervention.** [Mayer et al.](https://arxiv.org/abs/1801.06397) study synthetic properties and learning schedules for disparity and flow. [MegaSynth](https://arxiv.org/abs/2412.14166) tests large-scale procedural geometry with reduced semantics in reconstruction models. Their results motivate a geometric hypothesis, but a rendering improvement need not imply a pose gain. [BlendedMVS](https://arxiv.org/abs/1911.10127) is a possible external multi-view source after checking overlapping scenes and the Ω conversion. It is outside the eight published Ω sequence lists. Absence from a list cannot establish that a checkpoint never saw a scene.

For the pilot, choose an accessible source with aligned poses and depth. Start with a single source to avoid confounding real versus synthetic supervision. Match for reference image, frame count, valid depth fraction and overlap. Vary triangulation angle on mutually visible 3D points. Record rotation and baseline divided by depth. Pure camera rotation can produce large image displacement with no translation. Keep it as a separate diagnostic. If overlap and parallax cannot be varied independently, report the joint regime and the excluded fraction.

## 4. Can we use less data or compute?

[Data pruning scaling experiments](https://arxiv.org/abs/2206.14486) motivate retention curves. [D2 Pruning](https://arxiv.org/abs/2310.07931) combines difficulty with diversity. [JEST](https://arxiv.org/abs/2406.17711) studies joint example selection for multimodal learning. [GRASP](https://arxiv.org/abs/2606.06892) models interactions in predicted subset utility. Its geometry concerns sketch relationships. Camera geometry is a different signal. Test whether two top-ranked configurations are simply duplicates by comparing additive selection with a redundancy penalty and a diversity-only baseline.

[LESS](https://arxiv.org/abs/2402.04333) gives precedent for transferring selection from smaller models in instruction tuning. [Data Attribution Should Steer Pretraining](https://arxiv.org/abs/2611.19698) proposes evaluating reusable rules on fresh data including discovery cost. These motivate a design. Neither establishes that geometric utility transfers between models. [MaskedVGGT](https://arxiv.org/abs/2611.32297) provides an additional warning that the training objective can change performance at fixed update counts. Keep the objective fixed in the selection experiment.

Count unique scenes, unique frames, unique configurations, total image exposures, processed pixels, optimizer updates, accelerator time and preprocessing separately. Reducing the number of tuples may use every original frame. Report unique data savings only for the unit actually reduced. Compare fixed exposure outcomes first. For a compute claim, compare time to a predefined target including scoring, preprocessing, failed runs and any proxy training. Show one-use and amortized costs separately.

## 5. What would explain generalization?

[Bratulić et al.](https://arxiv.org/abs/2512.11508) probe correspondence and epipolar structure with attention interventions and input perturbations. [Li et al.](https://arxiv.org/abs/2609.24839) vary viewpoint span at fixed input count and observe degradation. Both motivate targeted evaluation. Neither identifies the training views responsible. Evaluate small and large parallax at matched view count and overlap, then cross both with held-out scene types. A gain confined to familiar appearances suggests a narrower conclusion.

[VGGT4D](https://arxiv.org/abs/2511.19971) extracts motion cues from a pretrained transformer at inference. To test whether training data improves dynamic transfer, hold that inference procedure fixed across checkpoints, report moving and static regions separately and compare with the unmodified inference path. Later test correspondence under occlusion with frozen features before task-specific fine-tuning. Defer human reconstruction and robotics until the base effect survives a second source.

## Scope of this search

This is a focused reconnaissance of 29 papers plus official release artifacts. Search routes were arXiv abstracts and full-text search, web search of proceedings and author-hosted papers, and upstream documentation and code. The review used abstract-level screening across the bibliography, with targeted methods checks on the closest work including PruNeRF, TRAK, MapAnything, trajectory error analysis and LDS validation. The [handoff](../HANDOFF.md) records implementation revisions. Recent preprints are treated as author reports. No result has been independently replicated here.

Representative queries included “training data attribution semantic segmentation”, “influence functions 3D reconstruction”, “VGGT data selection pretraining”, “multi-view sampling covisibility”, “training data attribution AdamW LDS”, “data pruning diversity”, and “VGGT dynamic scene transfer”. Screening prioritized studies that change training inputs or measure their effects, plus competing explanations from inference interventions. Inference-only view pruning and saliency maps answer different questions.

I found direct precedent for several components. Within this search I did not identify a study combining matched same-scene training substitutions, separate pose and depth effects on other scenes, and prospective validation against a geometry sampler in Ω. This is a candidate gap. Before claiming priority, extend citation tracing around PruNeRF, Ω and recent subset-attribution papers, and search conference submissions and alternate terms such as pair mining, active view acquisition and data mixing.

Continue with the [falsification plan](experiment-plan.md).

## Calibration control

Schöps, Sattler and Pollefeys (CVPR 2019) introduced the [ETH3D SLAM benchmark](https://www.eth3d.net/). Its [camera and trajectory documentation](https://www.eth3d.net/slam_documentation) supports a small rotation-only check on measured poses. See the [motion protocol](motion-protocol.md) for the sequence, license and evaluation limits.

## 5. LLM attribution as an experimental reference

Use the [Bergson fine-tuning leaderboard](https://bergson.readthedocs.io/en/latest/leaderboard.html) and its [public GPT-2 retraining bank](https://huggingface.co/datasets/EleutherAI/bergson-wikitext-gpt2-leaderboard-bank) to check two different questions. Can summed attribution scores predict held-out query changes over random deletions? Does removing the strongest predicted proponents actually change each query's loss? [MAGIC](https://arxiv.org/abs/2504.16430) differentiates through training to estimate sensitivity to individual example weights. The [reference protocol](tda-protocol.md) fixes the local adaptation, baselines and cross-order test. Use LESS as a later selection reference once prediction and targeted interventions have been evaluated.

## Curvature and training dynamics

[Grosse et al.](https://arxiv.org/abs/2308.03296) use EK-FAC to scale curvature-aware influence estimation to language models. The small projection here permits comparing corrected Kronecker diagonals with iterative products for the full GGN and exact Hessian. [Bae et al.](https://arxiv.org/abs/2405.12186) approximate unrolled differentiation in training segments (SOURCE). A diagonal version offers a trajectory comparison where Adam scales vary over time. Our [screen](benchmark-protocol.md) documents the simplified responses and the shared removal task.

[Wang et al.](https://arxiv.org/abs/2507.14740) introduce ASTRA, which preconditions Neumann iterations with EK-FAC. With zero initialization, equal damping and a unit first step, the first iterate gives EK-FAC influence. Further steps target the damped GGN system in the influence-function variant. Compare the three estimates on identical inputs to separate numerical accuracy from attribution quality.

## Real pose reference

[Schöps et al., CVPR 2017](https://www.eth3d.net/datasets) provide high-resolution calibrated DSLR scenes in the ETH3D multi-view benchmark. The [VGGT-Ω evaluator](https://github.com/facebookresearch/vggt-omega/blob/main/eval/README.md) releases pose and depth tests for ETH3D and Sintel. The [reproduction note](https://github.com/facebookresearch/vggt-omega/blob/main/reproduction.md) designates the retrained 416 checkpoint for benchmarking. Our [reference](eth3d-protocol.md) uses three prespecified real scenes and only the pose task. The other ten scenes remain a reserve.

## Post-checkpoint observations, 26 December 2026

The published training mix includes CO3Dv2 and DL3DV. For a stronger time boundary use the October flights by Matthew Guertin, [Früen Mill](https://huggingface.co/datasets/l2labs/abandoned-graffiti-mill-photogrammetry), [Thirteen Mission Waypoint Drone Survey, Plymouth](https://huggingface.co/datasets/l2labs/plymouth-mn-residential-survey-photogrammetry), [Stillwater Lift Bridge](https://huggingface.co/datasets/Matt1up/stillwater-lift-bridge-photogrammetry). The [split audit](drone-protocol.md) checks original capture dates against the exact checkpoint. This controls exact frame exposure conditional on the metadata. One photographer and three Minnesota sites give limited evidence about transfer to other domains.
