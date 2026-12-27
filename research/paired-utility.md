# When a larger support benefit hides worse reconstruction

27 December 2026. Exploratory replay of the [batch composition](balance-results.md) and [texture diversity](texture-results.md) experiments. Both studies trained two policies from matching initializations for four seeds. Each pair saw the same development queries. These are actual endpoint changes under paired policies. We have no prospective attribution predictions for these runs.

## Separate the two errors

Let M be the intact anchor error and R the repeated-anchor error. For a training change define Δ as changed minus baseline. Lower error is better. The absolute support benefit is G = R − M. The harm to that benefit is −ΔG = ΔM − ΔR. This sign convention lets positive values indicate harm for both reconstruction and benefit. Keep ΔM and ΔR for every query. The repeated anchor is a fixed-length control and does not establish single-image performance.

The motion column is ΔM for reinforcing queries minus ΔM for opposing queries matched by layout, axis, baseline and travel. Negative means the policy helped reinforcing cases more or hurt them less. This contrast describes the evaluation queries. The training interventions changed batch composition or texture diversity. They did not change the total proportion of reinforcing clips.

## Results

All entries are mean changes in thousandths of a point-error unit over 256 clips and four paired seeds per study. Use the unaligned score from the [original screen](support-results.md) and the per-clip scale fit from the [release comparison](reference-results.md) separately.

| Training change | Scoring | ΔM | ΔR | Benefit lost | Motion contrast |
|---|---|---:|---:|---:|---:|
| Random → balanced batches | Unaligned | +0.377 | +0.513 | −0.136 | −0.002 |
| Random → balanced batches | Scale fitted | +0.295 | +0.401 | −0.106 | +0.045 |
| One → ten textures | Unaligned | −80.514 | −82.471 | +1.957 | +2.001 |
| One → ten textures | Scale fitted | −60.392 | −59.035 | −1.357 | −1.461 |

- **Balanced batches illustrate the failure mode.** Unaligned intact error rose slightly in four of four seeds. The measured benefit grew in three because the repeated-anchor error rose even more. A gain-only objective would reward this behavior.
- **Texture diversity improved intact accuracy** in all four seeds under both conventions. The direction of the support benefit split two against two under each convention. The motion contrast changed sign with scale fitting in every seed. The measurement convention is part of the target.
- The two studies have different training cohorts. Compare paired policies within each study. Four seeds and sixteen shared layouts provide descriptive evidence. The retired proxy remains ineligible for the main benchmark.

## Implications for future attribution

Freeze separate predictions of ΔM and ΔR before evaluating a training replacement. Derive predicted harm to support benefit by subtracting predicted ΔR from predicted ΔM in common loss units. Do this before ranking. For cosine or other normalized scores use the gradient of the contrast objective directly, since subtracting normalized scores generally changes the result. Evaluate whether predictions transfer across independent training runs and whether selections improve intact error alongside benefit. Treat motion-specific effects as a separate paired contrast. A new resolution or endpoint requires a new protocol. The existing [v1 test](transfer-protocol.md) keeps its original unaligned endpoint and reserved scenes.

[Per-seed results](paired-utility.json) can be replayed with `python3 -m omega_pilot.paired_utility research` from the repository root. Source measurements are the archived jobs 29643 and 29651 on layouts 880000–880015. This calculation uses no new weight updates or accelerator time.
