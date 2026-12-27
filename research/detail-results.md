# Removing image detail worsened reconstruction but widened the measured support benefit

27 December 2026. **The primary hypothesis failed.** On fresh development layouts, frozen VGGT-Ω reconstructed the anchor more accurately from native images on all 16 layouts. With predicted calibration, degrading the images hurt the repeated-anchor control even more. The benefit measured against that control therefore grew. Replacing the predicted focal length with the true value during scoring reversed the result.

![Change in intact and repeated-anchor point error for each calibration convention, and the difference between those changes](detail-29775/reference.svg)

## Locked comparison

Following the [protocol](detail-protocol.md), both arms used the same 416 px RGB images from 16 layouts and 16 motions per layout. The degraded arm passed every frame through an antialiased bilinear resize to 64 px and a bilinear resize back to 416 px. Fractional intensities were retained. Each score averages Euclidean distance at 64 fixed anchor rays after a single positive scale fit per clip. This target-assisted comparison cannot assess metric scale. Repeating the anchor in all slots measures performance under duplication.

Define support benefit as repeated-anchor error minus intact error. A positive primary effect means native detail increases that benefit. The [full report](detail-29775/report.json) includes layout differences, all six conditions, focal errors and both calibration settings.

| Focal length used for scoring | Input | Intact error | Repeated anchor | Absolute benefit | Relative benefit |
|---|---|---:|---:|---:|---:|
| Predicted | Native | 0.28246 | 0.31822 | 0.03575 | 11.235% |
| Predicted | Degraded | 0.31645 | 0.36215 | 0.04570 | 12.618% |
| Known | Native | 0.26119 | 0.28135 | 0.02016 | 7.164% |
| Known | Degraded | 0.26573 | 0.27899 | 0.01326 | 4.751% |

- **Primary, predicted focal length.** Native minus degraded benefit was **−0.00994** (paired 95% interval −0.01436 to −0.00567). Only 1 of 16 layouts favored native on this contrast. Intact error increased by 0.03399 after degradation. Repeated-anchor error increased by 0.04393. Both arms passed the older 5% support screen.
- **Secondary, known focal length.** Native minus degraded benefit was **+0.00690** (0.00339 to 0.01070). Thirteen layouts favored native. Degradation increased intact error by 0.00454 and decreased repeated-anchor error by 0.00236. These results reuse the same depths. Only backprojection and the scale fit changed. No calibration labels were given to the model.
- **Other support controls.** With predicted calibration, the native advantage over the first repeated genuine support was 4.02%, versus 7.07% after degradation. Gains over mismatched supports were 7.15% and 11.95%. The direction of the native minus degraded contrast was negative for each of the five controls. The relative percentages are descriptive. The primary test used absolute differences.
- **Absolute reference.** A calibrated plane scored 0.28181. With predicted intrinsics, the native model beat the plane on eight layouts and the degraded model on zero. With known intrinsics both beat the plane on all sixteen. Native intact mean absolute log-focal error was 0.329 versus 0.715 after degradation. For the repeated anchor it rose from 0.545 to 1.285.

Intervals use 5,000 paired bootstrap draws of whole layouts with seed 881501, conditional on one checkpoint. An independent calculation using explicit inverse intrinsics and a least-squares solver reproduced all per-layout support contrasts within 3 × 10⁻¹⁶ and the primary interval to 10⁻¹².

## Decision

Close the resolution diagnostic here. The [previous comparison](reference-results.md) used separate renders and found a smaller benefit on the low-resolution input. Its layouts and low-resolution preprocessing both differ from this study. The combined evidence does not identify the cause of that discrepancy. The present intervention controls the source RGB. It still changes detail and image statistics together. The reversal under known focal length establishes sensitivity to calibration at scoring time. It does not establish the mechanism inside the model.

For training data attribution, keep intact error, repeated-anchor error and their difference together for every intervention. The [archived training pairs](paired-utility.md) show a similar failure mode when changing the training policy. The [next candidate](proxy-candidate.md) needs an absolute accuracy check and direct correspondence evidence alongside the support comparisons. Its proposed resolution requires a new registration before attribution. Keep [v1](transfer-protocol.md) and the held-out banks unchanged.

## Replay and resources

The [panel hashes](detail-29775/panel.json), [prediction metadata](detail-29775/frozen.json), [numeric predictions](detail-29775/frozen.npz), [environment](detail-29775/modules.txt) and [revision](detail-29775/revision.txt) are archived. Run from the project Python environment without a GPU or weights.

```bash
root=research/detail-29775
python3 -m omega_pilot.detail_report "$root"
python3 -m omega_pilot.detail_plot "$root/report.json" > /tmp/detail-29775.svg
python3 -m unittest discover -s tests -p 'test_detail*.py' -v
```

Generation used clean revision 563b2f3, the [pinned release](omega-diagnostic.md), Torch 2.10.0, CUDA 12.9 and NumPy 1.26.4. Both Tidewater def-jacobson jobs passed Slurm test submissions and exited 0. The [CPU preparation](../scripts/ref-prepare.sbatch) takes the full revision followed by `--detail`. The [GPU runner](../scripts/ref-frozen.sbatch) takes the revision, preparation job ID, SHA-256 of panel.json and `--detail`. All scratch directories follow the script stem and job ID.

| Job | Work | Elapsed | Weighted seconds |
|---|---|---:|---:|
| 29773 | One CPU, rendering and filtering | 59 s | 89,739 |
| 29775 | One B200 and two CPUs, frozen inference | 139 s | 2,960,700 |

Peak GPU allocation was 6.88 GiB. Reusing identical repeated anchors reduced the two arms to 2,592 four-frame clips. Total 0.0386 GPU-hours and 3,050,439 weighted seconds before decay. User FairShare read 0.157837 before and after. Queue clear. No model updates or adaptation jobs.
