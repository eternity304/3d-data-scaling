# 3D data scaling

Which training views teach transferable geometry? We study whether training data attribution can improve multi-view pretraining at a fixed budget.

- [Research review](research/literature-review.md) covers attribution, dense vision, geometric sampling, data efficiency and transfer.
- [Experiment plan](research/experiment-plan.md) defines the VGGT-Ω pilot, controls and decision criteria.
- [Bibliography](references/bibliography.bib) contains the primary papers. Entries for arXiv records use the first submission year.
- [Handoff](HANDOFF.md) records project state, cluster setup, upstream code and the next test.
- [Agent instructions](AGENTS.md) describe how to continue the work.

## Prospective comparison of scoring cameras

[Eight fresh scene pools](research/regime-results.md) showed little average benefit from switching scoring views to match evaluation. Read the [protocol](research/regime-protocol.md), [measurements](research/regimes-28370) and [CPU replay instructions](research/regime-replay.md).

## Balanced rotation experiment

The [follow-up study](research/balanced-results.md) holds the number of wide views fixed per batch. The AdamW update predictor improved selection, with a small absolute effect. The [measurements](research/balanced-28355) and analysis can be checked offline.

## First controlled experiment

The [VGGT-Ω pilot and replication](research/pilot-results.md) measured final-layer adaptation on synthetic scenes. The primary gradient ranking was inconsistent across scene pools. Read the [protocol](research/pilot-protocol.md) and [reproduction instructions](research/reproduce.md) before extending it. All per-scene metrics are available for [offline analysis](research/runs).

## Local checks

Run `python3 -m unittest discover -s tests -v` from the repository root. The offline analysis and repository checks run with the standard library. Use the [pilot environment](research/reproduce.md) for all geometry and model tests. No tests require GPU allocation or credentials.
