# Camera direction changes which training views look useful

25 December 2026 · [Locked protocol](motion-protocol.md) · [Measurements](motion-28374/summary.json) · [CPU replay code](../omega_pilot/motion_run.py)

**Decision.** Carry motion direction into the next controlled study. Matching the scoring camera direction to the evaluation direction helped on these synthetic scenes. The absolute effect is small, and the real-image evidence is mixed. Keep the training-only and random controls.

## What changed

We redirected the three support cameras while preserving the anchor, scene, focal length and signed baseline magnitudes. We reused the original +x data, assigned two pools each to +x, −x, +y and −y, and repeated the same comparison with all eight pools at +x. All 288 changed tuples retained their original anchor hashes. A change of path also changes rotation, translation and occlusion. The data cannot separate their individual contributions.

At the frozen VGGT-Ω checkpoint, each scoring gradient measures mean relative rotation error over the 32 training candidates of one pool. The gradients were nearly parallel when the cameras shared a path. Perpendicular paths produced the largest separation.

| Mean gradient cosine | Original +x, using assigned labels | Varied paths |
| --- | ---: | ---: |
| Same direction, different scenes | 0.99909 | 0.99888 |
| Opposite | 0.99903 | 0.63688 |
| Perpendicular | 0.99907 | 0.05913 |
| All different directions | 0.99906 | 0.25171 |

The corrected same-minus-different gap was **0.74714**, above the 0.1 screen. All six redirected pools had cosine below 0.9 against their own original gradient (range 0.033 to 0.577). Pool pairs overlap, so individual cosines are dependent.

## Did this help choose views?

Each choice was between two balanced assignments of narrow and wide training views, using the same 16 scenes. We compared the chosen arm's rotation error after four AdamW updates with the better arm's error. Each arm's error averages 16 evaluation tuples before comparing arms. The [previous study](regime-results.md) compared arms separately within each baseline, so its absolute costs use a different aggregation. Only the final 4,100 quaternion projection parameters changed.

| Scoring source | Excess on original (°) | Excess on varied (°) | Correct on varied |
| --- | ---: | ---: | ---: |
| Other pool, same direction | 0.000126 | 0.000155 | 82.8% |
| Other pool, opposite | 0.000108 | 0.000543 | 59.6% |
| Other pool, perpendicular | 0.000111 | 0.000786 | 51.6% |
| All mismatched sources, mean | 0.000110 | 0.000705 | 54.3% |
| Own training candidates | 0.000061 | 0.000292 | 76.6% |
| Random expectation | 0.000784 | 0.000822 | 50.0% |

The matched source saved 0.000550° over mismatched sources on varied paths. Subtracting the same contrast on the original data gives **0.000565°**. All eight pool effects were positive, from 0.000119° to 0.001057°. This passes the prespecified replication screen. The frozen mean angle was 2.292°. The effect concerns which of two updates to choose, a much smaller quantity than the average 0.07845° improvement across all varied arms. The eight pools share scoring sources, and these are reused development scenes. Avoid independent-trial significance claims.

### Exploratory camera swap

Could matching the training path alone explain the result? We held the redirected training updates fixed for each of the six changed pools. We scored using the same partner scenes under either +x or the redirected path. Then we evaluated the same held-out scenes under both paths. The [post hoc float64 control](motion-28374/crossover.json) favored the evaluation path in both directions in every pool.

| Scoring path | Evaluate +x, excess (°) | Evaluate redirected, excess (°) |
| --- | ---: | ---: |
| +x | 0.000078 | 0.000812 |
| Redirected | 0.004881 | 0.000174 |

## Real-image stress test

We used eight disjoint windows from the single [ETH3D cables_2 recording](motion-protocol.md) only for evaluation. The frozen angle was 1.38523°. Across all varied arms it fell by 0.04956° on average. Mean excess was 0.002776° for a scoring source sharing the synthetic training path, 0.003971° for mismatched sources and 0.004655° for random choice. The opposite source did slightly better at 0.002620°. The corrected advantage was positive in **four of eight** pools, with large contributions from pools 15 and 17. No unique synthetic path label applies to this clip. This checks transfer to one recording and cannot establish a real-world selection rule.

## Verification and cost

Job 28374 used def-jacobson, one B200 for 95 seconds, four CPU cores and 32 GiB. The [extraction record](motion-28374/complete.json) measures 89.1 seconds inside extraction. Peak allocated GPU memory was 5,766 MiB. The maximum rotation replay discrepancy was 0.00000644°. All 768 original training-only forecasts and 768 original mean arm errors matched exactly. The [float64 replay](motion-28374/summary-double.json) gave 0.00056534° synthetic gain. It checks arithmetic using the same cached model features.

Extraction used revision 1613ce4, analysis f471a1a and the [pinned environment](reproduce.md). The [manifest](motion-28374/inputs-real.json) records real indices, timestamps and hashes. The synthetic manifests use pool IDs 12 through 17. Job 28370 supplies all original rows. See the [protocol](motion-protocol.md) for the dataset credit, terms and design.

Run the archive tests with standard Python or reproduce the full analysis in the pilot environment with the upstream package on PYTHONPATH. The following replay needs the private scratch caches and no GPU.

```bash
python3 -B -m unittest discover -s tests -p test_motion_archive.py -v
source scripts/cluster-env.sh
base="$GEOMETRY_ROOT/runs/regimes-28370"
changed="$GEOMETRY_ROOT/runs/motion-28374"
dest=$(mktemp -d "$GEOMETRY_ROOT/runs/motion-replay.XXXXXXXX")
python -B -m omega_pilot.motion_run "$base" "$changed" "$dest/f32"
python -B -m omega_pilot.motion_run "$base" "$changed" "$dest/f64" --double
python -B -m omega_pilot.motion_crossover "$base" "$changed" "$dest/crossover.json"
cmp "$dest/f32/summary.json" research/motion-28374/summary.json
cmp "$dest/f64/summary.json" research/motion-28374/summary-double.json
cmp "$dest/crossover.json" research/motion-28374/crossover.json
```

**Next test.** Use cached paired +x and redirected evaluation features to vary the fraction of each direction in a target mixture. Predict choices from the corresponding weighted gradients of separate partner scenes. Compare against always using either direction, equal weighting and training-only scoring. Freeze the mixture grid and decision criterion before computing outcomes. This tests whether a path-conditioned rule can handle mixed motion without further GPU use.
