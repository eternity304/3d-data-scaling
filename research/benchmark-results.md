# Stage 2.5 | Comparing attribution methods on the VGGT-Ω rotation head

26 December 2026 · [Protocol and amendment](benchmark-protocol.md) · [Paired estimates](benchmark-summary.json) · [Reproduction](benchmark-replay.md)

**Keep gradient cosine as the reference.** Across 11 methods and one damping sensitivity check, no alternative clearly improved both deletion ranking and targeted removal over cosine. Trajectory attribution ranked random removals best on average but chose very different examples across scoring halves. The projected TRAK adaptation produced the largest mean targeted effect but did poorly on random removal ranking. These are different jobs for a score.

## Common evaluation

We reused the [development panel](ensemble-results.md) of 256 training tuples and 50 scene-disjoint synthetic queries. Each method uses the same 16 scoring orders and 16 separate evaluation orders where applicable. The frozen activation baseline has no training-order dependence. We compared against 100 random triple removals and replayed each new method's three highest-scoring training tuples per query. All interventions keep the original order, batch divisor and 32 AdamW steps. Positive scores predict an increase in loss on removal.

- **LDS** averages query-wise Spearman correlations between predicted sums and measured loss changes on random triples. **Shift** cycles the predicted query column by one while keeping the observed outcome fixed.
- **QLD** measures the loss change after removing the three highest-scoring tuples for each query, in millionths of squared chord loss. Higher is better for both tasks. Random removal averaged **+0.212**. Negative QLD means removal improved loss on average.
- **Shared** counts overlapping top-three choices between the first and last eight scoring schedules out of 150 possible. **Triples** counts distinct unordered sets across the 50 queries after averaging all 16 scorers. A stable method may give nearly every query the same examples.

| Method | LDS | Shift | QLD × 10⁶ | Shared | Triples |
| --- | ---: | ---: | ---: | ---: | ---: |
| Activation cosine | 0.141 | −0.031 | +0.652 | 150 | 49 |
| Gradient dot | 0.268 | 0.221 | −1.396 | 150 | 5 |
| Gradient cosine | 0.450 | 0.190 | +0.935 | 150 | 49 |
| TracInCP | 0.252 | 0.216 | −1.409 | 150 | 4 |
| TRAK adaptation | 0.284 | 0.006 | **+1.087** | 132 | 48 |
| Trajectory derivative | **0.489** | 0.080 | +1.063 | 15 | 38 |
| Diagonal SOURCE adaptation | 0.456 | 0.172 | −0.165 | 146 | 26 |
| EK-FAC influence | 0.265 | 0.217 | −1.405 | 150 | 4 |
| ASTRA-IF | 0.255 | 0.226 | −1.387 | 150 | 2 |
| Gauss–Newton CG | 0.255 | 0.226 | −1.387 | 150 | 2 |
| Exact Hessian CG | 0.256 | 0.228 | −1.319 | 150 | 3 |
| Exact Hessian CG, 10× damping | 0.259 | 0.223 | −1.435 | 150 | 4 |

For the trajectory derivative versus cosine, paired 95% schedule intervals span −0.158 to +0.151 for LDS and −0.476 to +0.725 for QLD in table units. For TRAK versus cosine the QLD interval spans −0.037 to +0.334, while the LDS interval spans −0.210 to −0.080. SOURCE came close on LDS, yet its QLD difference spanned −1.941 to −0.281. [All methods](benchmark-summary.json) have paired conditional and schedule intervals, including comparisons with random deletion for QLD. Schedule intervals resample scoring and evaluation independently for LDS and hold targeted choices fixed for QLD. These exploratory intervals do not correct for multiple comparisons. The same evaluation panel has been examined before.

## What the controls show

**Query specificity.** Raw gradient dot, TracInCP and the curvature methods each produced at most five distinct triples. A shifted query preserves much of their LDS. To probe shared effects after seeing this pattern, we centered the predicted and measured changes separately across the 50 queries within each random triple, then reranked the triples. This post hoc statistic describes how well each method predicts deviations from the average effect of a deletion.

| Method group | Centered LDS |
| --- | ---: |
| Diagonal SOURCE, trajectory | 0.494, 0.470 |
| TracInCP, gradient dot | 0.320, 0.292 |
| Exact Hessian, 10× damping | 0.316, 0.298 |
| ASTRA, Gauss–Newton, EK-FAC | 0.315, 0.315, 0.301 |
| TRAK, activation cosine, gradient cosine | 0.276, 0.264, 0.205 |

All centered shifted controls were negative. Agreement of the two centered evaluation halves was 0.480. Centering uses this particular query panel, changes the prediction target and cannot justify selecting examples. It suggests testing whether query-independent influence explains the difference between random deletion ranking and targeted removal.

**Numerical accuracy.** The final training gradient norm was 0.171–0.173. Estimated minimum Hessian eigenvalues were −0.770 to −0.763. Damping ranged from 1.144 to 1.155. The exact products agreed with independent autodiff within 2.7 × 10⁻¹⁵ on the checked direction. Every conjugate-gradient solve reached relative residual below 10⁻⁷ without retries. These checks establish numerical accuracy for the damped systems. The short optimization paths remain far from a verified stationary point.

The full-batch [ASTRA-IF](https://arxiv.org/abs/2507.14740) first iterate agreed with EK-FAC to within 1.1 × 10⁻¹⁹ in score. After 16 refinements the worst query residual per order fell from about 1.02 to 0.015–0.016. ASTRA and Gauss–Newton CG shared 150/150 choices and had mean tuple-rank correlation 0.99999. Both selected tuples 151 and 243 for every query. The third was 55 for 38 queries and 213 for 12. More accurate solution of this local model did not improve deletion prediction over EK-FAC on this panel. The [specific projection, damping and update approximations](benchmark-protocol.md) limit any generalization to the published methods.

## Decision

Before a larger run, design a matched removal comparison on fresh scenes. For each query compare removal of its own proposed triple with removal of a different query's triple matched on training scene and baseline exposure. Check match coverage and precision from archived measurements first. Freeze the methods, control construction and endpoints before collecting fresh outcomes. Keep cosine, trajectory, TRAK and diagonal SOURCE as contrasting candidates. Avoid scaling or choosing training data from the present results.
