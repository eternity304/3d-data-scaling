# Reference evaluation for VGGT-Ω attribution

25 December 2026. User direction supersedes the proposed [mixed training experiment](diversity-protocol.md). That experiment is on hold and has no results. The earlier pair-choice studies answer a curation question. They cannot serve as estimates of how well an individual example's influence predicts retraining.

## Source and decision

Use the [Bergson GPT-2 WikiText benchmark](https://bergson.readthedocs.io/en/latest/leaderboard.html) as the fine-tuning reference. Its [released bank](https://huggingface.co/datasets/EleutherAI/bergson-wikitext-gpt2-leaderboard-bank) permits an independent check of the metrics. See the [experiment code](https://github.com/EleutherAI/bergson/tree/main/examples/gpt2_wikitext_leaderboard), [TRAK definition 2.3](https://proceedings.mlr.press/v202/park23c/park23c.pdf) and [MAGIC](https://arxiv.org/abs/2504.16430). This is predictive attribution. [LESS](https://arxiv.org/abs/2402.04333) addresses subsequent targeted selection, requiring separate selection queries and fresh evaluation. Defer selection and additional camera experiments until we can defend the scores.

| Item | Published reference | Local adaptation |
| --- | --- | --- |
| Model and data | GPT-2 on WikiText | VGGT-Ω 416 quaternion projection on synthetic four-view inputs |
| Unit | 4,608 training text chunks | 256 training tuples from 128 scenes |
| Intervention | 46 chunks, about 1% | Three tuples, 1.17%, zero-weighted in place |
| Query | 50 held-out chunks | 50 four-view tuples from 50 separate development scenes |
| Prediction test | 100 random removal sets, rank correlation per query | Same number of sets and queries with the same estimator |
| Targeted test | Remove each query's highest-scoring proponents | Same ranking intervention plus random cost and wrong-query control |
| Robustness | Score once, replay with a different seed | Change data order only, with the identical initial checkpoint |
| Training | Four epochs, LM objective and schedule | Four epochs, constant AdamW 1e-5, no weight decay, batch 32, float64 |

Absolute results across the two tasks are not directly comparable. Use agreement with reference measurements to validate the statistics. Use local comparisons to judge methods. Do not call this full pretraining attribution.

## Reproduce the reference first

EleutherAI, Apache-2.0, dataset revision a9917de8a494bdf4ee272e4b1ac1eaab17f169bd. The [verification record](bergson-reference.json) pins every public measurement file used. Recompute MAGIC same-seed and cross-seed LDS, aggregate raw gradient dot scores by actual removed IDs, and check both methods' top-removal losses. Verify the published means, per-query values at their reported precision and 10,000-draw intervals. This is a reproduction from artifacts without retraining GPT-2. For QLD use the [reference implementation](https://github.com/EleutherAI/bergson/blob/main/examples/gpt2_wikitext_leaderboard/qld_from_filters.py) estimator of filtered loss minus intact loss. Keep random removal separate to avoid conflating raw change and lift over random.

## Locked local experiment

Reuse only the original +x data from [job 28370](regime-protocol.md). Concatenate pools 10–17, preserving the original 32 training rows per pool. Sample no scoring rows. Take one evaluation tuple per scene in round-robin pool order, alternating narrow and wide by query index plus within-pool scene index, stopping at 50. Record indices and verify scene disjointness. Earlier aggregate studies have examined this development set. Query-specific losses may be differentiated for attribution and targeted removal only. This does not make them an independent evaluation of a learned sampler.

Use NumPy default_rng(42) for a new permutation per epoch. Use 43 for the alternate order. Zeroing a removed tuple keeps its position and the batch denominator of 32. Every arm starts with the identical pretrained head and zero Adam moments. Use squared chord loss averaged over the three supports for both training and evaluation. Higher scores predict increased query loss after deletion. Use the same 100 distinct sorted three-ID sets drawn without replacement inside each set with default_rng(20261225) for all methods and both orders.

1. Compute a MAGIC-style derivative by differentiating through the complete 32-step update sequence with one continuous weight per training tuple, shared across epochs. Negate the final query loss derivative at unit weights. Compare the full unroll with PyTorch AdamW and finite differences before using the results.
2. Use final-checkpoint unprojected training/query gradient dot product and cosine as reference baselines. Include training gradient norm and the same trajectory score assigned to the next query cyclically. The latter tests whether a globally useful ranking suffices. Fix all scores and top-three sets before the removal runs. Break ties by lowest ID.
3. For each training order, compute each query's intact loss, random-removal change and top-removal change. LDS is mean query Spearman between the summed scores of removed tuples and measured loss increases. Report QLD and its lift over the random-removal mean. Use the reference bootstrap with seed 0, resampling precomputed rank rows for LDS and queries for QLD. Report paired method differences. Intervals are conditional on this fixed dataset and optimizer setup.
4. Use the alternate order as the primary generalization check. Require positive lower paired 95% bounds for trajectory LDS versus dot and wrong-query, and for trajectory QLD versus random and wrong-query, before proposing a new source for trajectory attribution. Also report the comparison against cosine and norm. A failure calls for diagnosing the estimator, task or query specificity before scaling. No GPU allocation.

The intent is to test both global prediction and the extreme of the ranking. A method can succeed at one and fail at the other.
