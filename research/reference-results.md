# VGGT-Ω benefits from distinct views at native resolution

26 December 2026. **Use the released 416 px reproduction model as a reference for how much extra views help.** Three distinct supports reduced anchor point error by **9.39%** versus repeating the anchor and **3.88%** versus repeating the first genuine support. Both comparisons favored distinct views on all 16 layouts. The [locked screen](reference-protocol.md) passed. Absolute reconstruction on these synthetic scenes was weak, even with target-assisted scale fitting.

![Paired reductions in reconstruction error for the release and six proxy groups](reference-29654/reference.svg)

## What changed with the input

We held each anchor and its 64 target rays fixed across 16 motions and six support conditions. Each entry averages the same 256 clips. Lower point error is better. Each percentage gives the drop from that row's control to intact. The primary input was rendered at 416 px. The secondary input used the exact proxy RGB at 64 px, enlarged to 416 px.

| Support images | Native error | Native gain | Resized error | Resized gain |
|---|---:|---:|---:|---:|
| Three distinct | 0.34638 | — | 0.41147 | — |
| Anchor repeated | 0.38227 | 9.39% | 0.42527 | 3.24% |
| First support repeated | 0.36037 | 3.88% | 0.42073 | 2.20% |
| Next scene at same motion | 0.36866 | 6.04% | 0.42979 | 4.26% |
| Second support repeated | 0.36887 | 6.10% | 0.42274 | 2.67% |
| Third support repeated | 0.35489 | 2.40% | 0.42121 | 2.31% |

The native absolute improvement was 0.03589 against repeated anchor (paired 95% interval 0.03046–0.04172) and 0.01399 against repeated first support (0.01101–0.01693). For resized inputs it was 0.01380 (0.01112–0.01638) and 0.00926 (0.00772–0.01083). The resized anchor gain missed the 5% threshold. Intervals resample whole layouts 5,000 times and condition on the checkpoint. Rerendering changes texture sampling and aliasing. The comparison cannot isolate resolution alone.

**Calibration matters.** Replacing both predicted focal ratios with ground truth during backprojection and refitting scale left native gains of 7.22% and 2.78%. The corresponding resized gains fell to 1.42% and 0.12%. These are scoring sensitivities. The network saw the same images and received no calibration labels.

## Absolute accuracy and the proxy decision

As an **exploratory check after scoring**, a frontoparallel plane at constant depth with known focal ratio one and the same scale fit scored **0.34579**. Native VGGT-Ω with predicted intrinsics scored 0.34638, beating that plane on nine layouts. With known focal ratio it scored 0.32311 and beat the plane on all 16. The corresponding resized errors were 0.41147 and 0.34084. The plane uses the true calibration, so the known-focal comparison is the closest match. The plane check has no role in the locked decision.

| Frozen proxy group | Intact error | Gain vs anchor | Gain vs first support | Gain vs mismatch |
|---|---:|---:|---:|---:|
| 200 layouts | 0.17646 | 1.21% | 1.60% | 2.86% |
| 2,000 layouts | 0.14436 | 1.32% | 0.41% | 3.65% |
| Random batches | 0.14138 | 1.16% | 0.41% | 3.07% |
| Balanced batches | 0.14168 | 1.23% | 0.42% | 3.02% |
| One texture | 0.23825 | −0.01% | 0.59% | −0.09% |
| Ten textures | 0.17785 | 0.75% | 0.58% | 4.94% |

All six proxy groups had lower absolute error than the release. Their training used the same renderer family. The largest single proxy gain against repeated anchor was 2.56% after scale fitting. No state cleared 5%. Before fitting scale, replay matched all 30,720 [original errors](support-results.md) to within 5.2 × 10⁻⁸. The two screens answer different questions. Least squares minimizes squared distances, so the reported mean distance can increase after fitting. Neither screen qualifies the current proxy.

**Next experiment.** On fresh development layouts, hold the 416 px scene fixed and downsample that same render with antialiasing before resizing. Compare native and degraded inputs with both predicted and known calibration, a plane baseline, and the same support controls. This separates loss of image detail from changes in the renderer. Require evidence of both useful support information and adequate absolute geometry before investing in a new proxy. The [attribution benchmark](transfer-protocol.md) still requires independent trained states and retraining outcomes. No TDA conclusion follows from one frozen model.

## Reproduction

The [input manifest](reference-29654/panel.json), [release metadata](reference-29654/frozen.json), [20 proxy state hashes](reference-29654/proxy.json), [modules](reference-29654/modules.txt) and [complete report](reference-29654/report.json) accompany the compressed predictions. The arrays store 64 depths followed by horizontal and vertical focal ratios, ordered by input or checkpoint, control, then layout and motion. Both archives include identical target depths. The scorer checks file digests and dimensions. Replay from the repository root in the project Python environment without the original weights or GPU.

```bash
root=research/reference-29654
python3 -m omega_pilot.reference_report "$root"
python3 -m omega_pilot.reference_plot "$root/report.json" > /tmp/reference-29654.svg
python3 -m unittest discover -s tests -p 'test_reference*.py' -v
```

All jobs ran from clean revision [b1abcf4](reference-29654/revision.txt) under Tidewater def-jacobson after Slurm test submissions. The scripts take the full revision as their first argument. The GPU script also takes the preparation job ID and SHA-256 of panel.json. For regeneration use the [pinned model and data protocol](reference-protocol.md) and the original scratch checkpoints. Scratch run names follow the script stem plus job ID.

| Job | Script | Allocation | Elapsed | Weighted seconds |
|---|---|---|---:|---:|
| 29649 | [Preparation](../scripts/ref-prepare.sbatch) | 1 CPU | 54 s | 82,134 |
| 29651 | [Proxy replay](../scripts/ref-proxy.sbatch) | 1 CPU | 141 s | 214,461 |
| 29654 | [Frozen release](../scripts/ref-frozen.sbatch) | 1 B200, 2 CPUs | 139 s | 2,960,700 |

All exited 0. Total 0.0386 GPU-hours and 3,257,295 weighted seconds before decay. Peak allocated GPU memory was 6.88 GiB. The queue was clear and user FairShare read 0.157837 at both checks. No training or adaptation. The model ran on 2,592 clips after deduplicating identical repeated anchors. Raw renders and weights remain in scratch.
