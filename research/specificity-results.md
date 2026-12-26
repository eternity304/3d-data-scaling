# What do high-scoring training examples help?

26 December 2026 · [Locked protocol](specificity-protocol.md) · [All estimates and intervals](specificity-28405/summary.json) · [Scoring diagnostics](specificity-28405/checks.json)

**There is a scene-specific signal even at a fixed camera baseline.** Gradient cosine, projected TRAK, the trajectory derivative and activation cosine passed both planned tests. For gradient cosine and TRAK, much of the average scene effect came from the wide views. Baseline choice also changes the rotation target, visibility and loss scale. This finding motivates the [controlled gallery](gallery.md).

## Comparing the same removal across recipients

The previous [archive check](specificity-audit.json) yielded no distinct matched triples. We instead evaluated every proposed deletion on every recipient. For each query we removed the method's top three training tuples, then measured that model's loss change for the original query, for the other 31 scenes with the same baseline and for the other baseline in the same scene. Averaging the paired differences cancels both a query-independent deletion effect and a deletion-independent recipient effect.

The queries cover 32 synthetic scenes that were new to the attribution experiments. These images had been used in a previous balanced sampling study. This is a development validation with new orders. The new gallery test layouts were excluded.

All values are millionths of squared chord loss, except the number of distinct triples across 64 queries. **Own** is mean loss after removal minus intact loss. **Scene** and **camera** subtract the other-scene and other-baseline controls respectively from Own. Positive gaps mean the original query was more affected. Bold gaps passed the planned positive tests after Holm correction across 22 comparisons and both interval checks.

| Method | Own | Scene | Camera | Distinct triples |
| --- | ---: | ---: | ---: | ---: |
| Activation cosine | +0.987 | **+0.297** | **+0.907** | 63 |
| Gradient dot | −1.246 | **+0.028** | +0.193 | 3 |
| Gradient cosine | +1.464 | **+0.608** | **+1.359** | 63 |
| TracInCP | −1.247 | **+0.030** | +0.296 | 2 |
| TRAK adaptation | +1.557 | **+0.644** | **+1.355** | 64 |
| Trajectory derivative | +1.234 | **+0.492** | **+0.696** | 40 |
| Diagonal SOURCE | −0.324 | **+0.299** | +0.396 | 18 |
| EK-FAC influence | −1.198 | +0.021 | +0.126 | 3 |
| ASTRA-IF | −1.153 | +0.005 | +0.013 | 4 |
| Gauss–Newton CG | −1.153 | +0.005 | +0.013 | 4 |
| Exact Hessian CG | −1.083 | +0.011 | −0.118 | 4 |

Gradient cosine's scene gain was +0.608 (scene interval +0.418 to +0.798, order interval +0.441 to +0.774). TRAK's was +0.644 (+0.448 to +0.840 and +0.527 to +0.759). Each test compares the method to its own control. They do not establish a winner between methods. In particular, even activation similarity passes both controls. It belongs in any future selection study.

## Why ranking, specificity and selection can disagree

SOURCE illustrates the distinction. Its top choices were more relevant to the intended scene than to other scenes, yet deleting them **reduced** absolute loss on average. A relative gain alone cannot certify that the selected examples help. The curvature methods frequently returned the same triple for both views of a scene (24–26 of 32 pairs). Such ties contribute exactly zero to the average camera contrast for that pair. This leaves little opportunity for camera-specific selection. The experiment does not identify why those scores concentrate.

| Scene gain by query baseline | Narrow | Wide |
| --- | ---: | ---: |
| Activation cosine | +0.033 | +0.561 |
| Gradient cosine | +0.088 | +1.129 |
| TRAK adaptation | +0.128 | +1.160 |
| Trajectory derivative | +0.213 | +0.770 |
| Diagonal SOURCE | +0.189 | +0.409 |

These strata are descriptive. We did not test a difference between strata. The order intervals condition on fixed scoring ensembles. The scene intervals and permutation tests rely on exchangeability of scene pairs or within-pair labels under the respective nulls. Baseline bundles were generated deterministically. The comparison cannot isolate parallax or establish a causal effect of motion alone. No ranking is approved for data selection.

## Reproduction

Run from the repository root with Python 3.11 and NumPy 1.26.4. The offline report verifies the frozen design and selections and reuses the complete cross-query outcome tensor.

```bash
export OPENBLAS_NUM_THREADS=1
python3 -B -m omega_pilot.specificity_analysis research/specificity-28405
python3 -B -m unittest discover -s tests -p 'test_specificity*.py' -v
```

Job 28405 at bda11e5 on def-jacobson reused jobs 28355 and 28370. The [design](specificity-28405/design.json) contains scene IDs, RGB hashes, training indices and schedules. [Replay script](../scripts/specificity.sbatch) uses the pinned upstream and [environment](specificity-28405/packages.txt). Under scratch runs/specificity-28405/replay the raw per-schedule scores were checked against their frozen digest and means before archival. The 248 unique triples required 3,968 deletion replays plus 16 intact runs. One CPU, 4 GiB, 139 elapsed seconds at billing 1521, 211,419 weighted seconds before decay and zero GPUs. No retries.
