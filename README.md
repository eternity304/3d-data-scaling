# 3D data scaling

Which training views teach transferable geometry? We study whether training data attribution can improve multi-view pretraining at a fixed budget.

- [Research review](research/literature-review.md) covers attribution, dense vision, geometric sampling, data efficiency and transfer.
- [Experiment plan](research/experiment-plan.md) defines the VGGT-Ω pilot, controls and decision criteria.
- [Bibliography](references/bibliography.bib) contains the primary papers. Entries for arXiv records use the first submission year.
- [Handoff](HANDOFF.md) records project state, cluster setup, upstream code and the next test.
- [Agent instructions](AGENTS.md) describe how to continue the work.

The first milestone is evidence gathering. No model results are claimed. Start with the within-scene view substitution test proposed in the review before planning large runs.

## Local checks

Run `python3 -m unittest discover -s tests -v` from the repository root. This checks the research references and scratch environment without network access, GPU allocation or knowledge of any token value.
