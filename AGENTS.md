# Working in this repository

Read [HANDOFF.md](HANDOFF.md) and the [review](research/literature-review.md) before starting. Keep the handoff current when you learn a cluster constraint, change a research decision or finish an experiment. Include evidence, dates, paths and one concrete next action. Distinguish observed facts from proposals.

## Cluster and data

- User instruction, 2026-12-26. Never train a model from scratch on Tidewater, including tiny pilots and retries. Small fine-tuning of existing checkpoints is allowed there. Reserve all from-scratch training and large pretraining for Trillium after verifying access, account, storage and billing. Never fall back to Tidewater when Trillium is unavailable.

- Conserve the group’s fair share. Reuse existing measurements and run lightweight CPU checks first. Before allocating a GPU, identify the decision it will inform, estimate GPU-hours, check current fair share and choose the smallest useful run. Record actual usage including retries. Avoid idle allocations, broad sweeps and automatic scale-up.
- Keep source, small configs, provenance and research notes in Git. Use `source scripts/cluster-env.sh` in Bash before downloads or runs. Use the user's scratch space first. The fallback project allocation is documented in the handoff.
- Submit from this clone on /project or from scratch. On Tidewater use `--account=def-jacobson`. On Trillium GPU (scheduler name `grillium`) the user authorized def-lindell or def-karans. Only def-lindell of these was visible on 2026-12-26. Keep code under /project/def-lindell/harryscz and all Slurm output, data, environments and checkpoints in user scratch. Use one GPU with --gpus-per-node=1 and debug for short experiments. Keep training and heavy preprocessing off the login node. Test resource requests with `--test-only` first.
- Use the private Hugging Face credential through its standard file interface. Never read it into logs, paste it into a script, save it in Git or pass it on a command line. Never copy it into shared storage.
- Record dataset source, version, usage terms, split IDs and preprocessing before training. Keep evaluation scenes separate. Never use final test performance to select training data.

## Engineering and research

- Inspect Git status first and preserve other contributors' edits. Keep changes scoped and commits reviewable. Do not push without authorization.
- Keep data loading, view sampling, model outputs, scoring and evaluation separately testable. Prefer small typed interfaces, explicit configurations and deterministic fixtures. Keep machine-specific settings out of library code.
- Run `python3 -m unittest discover -s tests -v` and check the diff before handoff. Add tests alongside new behavior.
- For each experiment record the Git revision, upstream versions, resolved config, split and sample manifests, seeds, job IDs, resource usage and metrics. Keep large files in scratch, with enough information in Git to regenerate them.
- Treat literature claims, hypotheses and measured results separately. Link claims to primary sources and keep the bibliography synchronized. Document failures that would otherwise be repeated.
