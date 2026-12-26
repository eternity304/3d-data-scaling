# Does order averaging improve attribution?

26 December 2026 · [Locked comparison](ensemble-protocol.md) · [Full estimates](ensemble-28398/summary.json) · [Stability checks](ensemble-28398/audit.json) · [Reproduction](ensemble-replay.md)

**Averaging helped trajectory attribution. Its advantage over gradient cosine remains unresolved.** Keep cosine as the reference for the next validation. It produced nearly the same ranking performance from a single scorer and substantially more reproducible top choices. Neither method cleared the prespecified superiority screen for selection.

## Independent schedules

Following [MAGIC, section 5](https://arxiv.org/abs/2504.16430), we averaged predicted effects over different training permutations. Following [Vary et al.](https://arxiv.org/abs/2611.19451), we separated scorer and evaluator randomness. We used the [Bergson GPT-2 benchmark](https://github.com/EleutherAI/bergson/tree/main/examples/gpt2_wikitext_leaderboard) definitions for ranking and proponent removal. This adapts the evaluation procedure to 3D.

The 16 scoring runs (6100–6115) and 16 evaluation runs (7200–7215) share no schedules with one another or with the original runs (42–47). Scores, checks and targeted deletions were hashed before evaluation. All 100 random deletion triples were new, covering 170 of 256 training tuples. The 50 queries come from separate scenes from training. We reused the [development scenes and rotation-only model](tda-protocol.md). These results test transfer across orders and removal sets. They do not test unseen imagery, full pretraining or depth.

For each method, average the signed score for each training tuple and query across the 16 scoring runs. Sum the three scores in each removal set. Independently, average the measured loss increases over the 16 evaluation runs. Compute Spearman correlation across the 100 sets for each query, then average across queries. This is the linear datamodeling score (LDS). A higher score means better ranking. The **single-order comparison** averages the 16 individual scorers' LDS values against exactly the same averaged evaluation target.

![LDS depends on ensemble size for trajectory attribution, while cosine is nearly flat](ensemble-28398/curve.svg)

| Scoring orders | Trajectory LDS | Gradient cosine LDS |
| ---: | ---: | ---: |
| 1 | 0.2351 | 0.4491 |
| 2 | 0.3192 | 0.4491 |
| 4 | 0.3757 | 0.4493 |
| 8 | 0.4689 | 0.4494 |
| 16 | 0.4887 | 0.4495 |

The difference between 16 and one trajectory scorer was **+0.254**. Both paired intervals excluded zero. Cosine changed by only +0.0004 and its schedule interval included zero. The curve uses disjoint groups within each size. Its points reuse the same orders across sizes, so it cannot identify an optimal ensemble size.

## What the paired comparisons establish

| Contrast | Observed difference | 95% over sets or queries | 95% over schedules |
| --- | ---: | ---: | ---: |
| LDS, 16 trajectories minus average single | +0.254 | +0.164 to +0.339 | +0.091 to +0.282 |
| LDS, trajectory minus cosine | +0.039 | −0.118 to +0.193 | −0.158 to +0.151 |
| LDS, trajectory minus wrong query | +0.409 | +0.338 to +0.484 | +0.262 to +0.386 |
| LDS, cosine minus wrong query | +0.259 | +0.204 to +0.316 | +0.202 to +0.270 |
| QLD, trajectory minus cosine | +0.128 | −0.121 to +0.368 | −0.476 to +0.725 |
| QLD, trajectory minus random | +0.852 | +0.580 to +1.149 | +0.324 to +1.404 |
| QLD, cosine minus random | +0.723 | +0.452 to +1.046 | +0.565 to +0.882 |

QLD is the mean query loss increase when removing the three highest-scoring tuples for that query relative to intact training. All QLD entries are in millionths of squared chord loss. Positive means that removing the examples hurt the query. Raw QLD was 1.063 for trajectory, 0.935 for cosine and 0.212 for random deletion in those units. The mean intact loss was 0.001385. Thus even the larger top-removal effect is only about 0.077% of intact loss. Both methods also beat their shifted-query rankings on QLD under both interval calculations. Choosing useful training data requires a separate prospective test.

**Uncertainty.** The first interval conditions on the fitted scorers and evaluation schedules, resampling fixed rank rows for LDS or queries for QLD (10,000 paired draws). The second uses 2,000 paired draws of whole schedules. For LDS it independently resamples the scoring and evaluation panels and reranks both averages. For QLD only evaluation orders are resampled because a new scoring ensemble could choose unmeasured triples. These intervals target different sources of uncertainty. They are percentile summaries. Resampling schedules with replacement can lower effective diversity and shift the distribution of a nonlinear rank statistic, so endpoints need not bracket the observed estimate. We do not apply a noise correction.

The two evaluation halves agreed at 0.444 LDS. Against individual evaluation orders, the 16-member scorers averaged 0.252 for trajectory and 0.216 for cosine. The larger headline numbers describe a target averaged over training randomness. The earlier [failed transfer test](tda-results.md) remains valid for its own target.

## Are the highest-scoring examples reproducible?

| Two disjoint eight-member scoring halves | Trajectory | Cosine |
| --- | ---: | ---: |
| LDS on the shared evaluation target, halves A / B | 0.451 / 0.487 | 0.449 / 0.449 |
| Top-three QLD × 10⁶, halves A / B | 0.848 / 1.479 | 0.935 / 0.935 |
| Same-query shared tuple IDs out of 150 slots | 15 | 150 |
| Queries with identical top-three sets out of 50 | 0 | 50 |

The first two rows were planned. The overlap audit is exploratory. It counts shared IDs within each query, ignoring rank within the three. Cosine's stability does not prove its choices are optimal. Across all 16 scorers, trajectory assigned 96.7% of its proponent slots to wide views, covering 31 unique tuples. Cosine assigned 53.3% to wide views, covering 101. The methods shared only nine slots. Trajectory produced larger mean QLD on eight of the 16 evaluation orders. Dropping any one scorer or evaluator still gave a positive LDS difference for trajectory, but neither paired uncertainty interval for that comparison excluded zero.

## Exploratory check for camera baseline

Could the trajectory method simply be counting wide views? Ranking all 100 sets by their count of wide tuples alone gave LDS 0.278. In a [post hoc check](ensemble-28398/geometry.json), we compared rankings only within groups that shared the same count.

| Wide tuples in each triple | Sets | Trajectory | Cosine |
| ---: | ---: | ---: | ---: |
| 0 | 17 | 0.793 | 0.535 |
| 1 | 36 | 0.435 | 0.316 |
| 2 | 36 | 0.431 | 0.335 |
| 3 | 11 | 0.617 | 0.577 |

Weighting within-group correlations by the number of removal sets gave 0.515 for trajectory and 0.389 for cosine. Wrong-query scores dropped to 0.058 and 0.112 respectively. This gives evidence for a query-specific signal beyond counting wide tuples. The trajectory advantage of 0.126 has a paired schedule interval of −0.084 to +0.230. These groups are small, especially at the extremes. The analysis does not measure the utility of the actual selected triples after matching their geometry, or the isolated effect of baseline.

**Next decision.** Retain cosine as the low-cost reference. A stronger prospective test would compare top removals against alternatives with the same scene IDs and baseline counts on fresh data. Require a plan for precision and scoring cost first. No GPU scaling or deployment is justified by the current result.
