# Where does the camera model lose correspondence?

26 December 2026. **The small model retains some patch correspondence, but training weakened our ability to retrieve it by cosine similarity.** Both seeds missed the [prespecified comparison](retrieval-protocol.md) with random initialization. We found no consistent direction in the final camera-token contrasts. Keep camera TDA on hold. This diagnostic concerns the 417,352-parameter pilot and its synthetic development scenes. It does not evaluate the released VGGT-Ω model.

![Retrieval accuracy by layer, displacement and control](retrieval-28493/layers.svg)

## Primary result

The test asks which of 64 patches in a support view contains the projected anchor patch center. Of 196,608 anchor patch queries across the 1024 clips and three support views, 155,854 centers passed the visibility test. Of those, 15,172 had less than half-patch agreement and were kept in a separate group. The primary group contains 58,218 visible queries that moved at least eight pixels and had at least 32 of 64 anchor samples land visibly in the target. The texture pairs share geometry and the queries are correlated. All results average over the 32 layouts, with paired 95% bootstrap intervals stratified by axis and conditional on the training seeds.

| Seed, 2000 training scenes | Final top-one | Difference from random weights | Difference from mismatched texture |
| --- | ---: | ---: | ---: |
| 74001 | 16.08% [14.63, 17.42] | −6.02 pp [−7.12, −4.96] | +12.05 pp [10.52, 13.47] |
| 74002 | 15.39% [13.97, 16.67] | −6.06 pp [−7.14, −5.03] | +11.46 pp [9.94, 12.86] |

Uniform random choice gives 1.56%. Randomly initialized networks are a much stronger control. Their features already preserve appearance similarity through shared image processing. Final trained retrieval of 15.74% beat the texture swap at 3.98% and fell below untrained retrieval at 21.78%. The 200-scene models achieved 15.03%. Extra scenes helped the [point objective](stage1-results.md) considerably more than they changed this matching statistic.

## Where the measurements change

- **Patch projection.** Flattened RGB cosine reached 39.35% on the large shifts. The initial and trained patch projections gave 30.69% and 30.91%. There is substantial signal even after patchification. For displacements under four pixels, always choosing the same grid position would score 95.10%. It gets zero on the large shifts.
- **Attention blocks.** Adding positional embeddings barely moved retrieval. After the first local and first cross-view blocks the trained features gave 25.71% and 21.52%. By the second cross-view block they gave 17.52%, already 6.02 percentage points below the untrained counterpart. Subsequent blocks brought little recovery. The fourth cross-view block processes only camera and register tokens.
- **Attention preferences.** When each head is conditioned on a single support view's patches and the probabilities are averaged, the three trained blocks achieved 1.38%, 1.96% and 1.63%. Swapping textures gave 1.33%, 2.07% and 1.69%. These rankings give little evidence for explicit appearance matching. They do not test what is encoded in values, multi-head combinations or other nonlinear readouts.
- **Camera tokens.** The sign of the final travel and turn contrast agreed with other same-axis scenes 54.7% and 53.1% of the time. Mismatched textures gave 54.7% and 54.7%. The intact final contrast vectors match the earlier independent extraction within numerical tolerance. No location of a unique causal bottleneck follows from these comparisons.

The average patch displacement ordered opposite travel and turn correctly on 83.8% and 80.6% of pairs using the final features. Yet these scores stayed at 81.0% and 79.8% with mismatched textures. A tempting high direction score therefore gives weak evidence that the same surface was identified. Geometry, occlusion and motion-dependent appearance cues survive the swap. Prefer direct retrieval with the texture control when testing correspondence.

## Exploratory checks after the primary screen

[Full per-head and centered results](retrieval-detail-28498/summary.json). Subtracting the spatial mean of each view's features before cosine retrieval gave 16.26% for the final trained tokens versus 22.70% at initialization. The paired difference was −6.43 percentage points [−7.42, −5.48]. A shared feature offset alone does not explain the result.

| Block | Head 1 | Head 2 | Head 3 | Head 4 |
| --- | ---: | ---: | ---: | ---: |
| Cross 1 | 1.40% | 1.57% | 1.56% | 1.27% |
| Cross 2 | 1.62% | 1.53% | 1.51% | 2.16% |
| Cross 3 | 0.38% | 0.73% | 1.92% | 1.62% |

These are trained head accuracies for the large shifts, averaged over seeds. Individual seed and head combinations spanned 0.29–2.68%. Relative to swapping textures, the largest improvement averaged across seeds at a given head index was 0.11 percentage points. The highest scoring head index (cross 2, head 4) scored 2.23% with swapped textures. Head indices need not denote equivalent functions across seeds. There is little evidence here that averaging alone concealed a strong matching head.

## Decision

Do not spend on a larger run or a camera-only head change based on this result. The trained versus initial gap is visible by the first two block pairs, before the camera output. A cosine probe cannot distinguish information loss from a learned change of representation. The next informative experiment is a small matched comparison of the existing joint objective with and without explicit visible-patch matching supervision on Trillium. Use training scenes only for supervision, matched initialization and token budgets, and ask whether improved correspondence also improves held-out camera direction and angular error over stationary predictions. If only retrieval improves, investigate camera aggregation. Require verified Trillium access and billing before any from-scratch runs. No training was performed here.

## Reproduction and accounting

Job 28493 at ad0fa4d took 93 CPU seconds. The exploratory check, job 28498 at e4dec46, took 69 CPU seconds. Each used one CPU and 4 GB on def-jacobson. Total 246,402 weighted seconds before decay, with zero GPU time. Private scratch runs/retrieval-28493 and runs/retrieval-detail-28498 contain the original outputs. Git stores both compact archives with hashes, revisions and package lists. The validation, gallery, ETH3D and drone reserves remained closed.

See the [primary summary](retrieval-28493/summary.json), [design](retrieval-28493/design.json) and [follow-up design](retrieval-detail-28498/design.json). From the clone in the project environment, the following commands reproduce the reports and the figure on standard output without model inference.

```bash
python -B -m omega_pilot.patch_report research/retrieval-28493
python -B -m omega_pilot.patch_report research/retrieval-detail-28498
python -B -m omega_pilot.patch_plot research/retrieval-28493/summary.json
```
