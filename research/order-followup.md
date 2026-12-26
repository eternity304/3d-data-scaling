# Follow-up · Immediate batch versus other steps

26 December 2026. Exploratory follow-up to the [fixed-panel diagnostic](order-protocol.md). With the actual batches, mean query LDS rose to 0.693 from 0.301 for timing alone and 0.143 without the second-moment derivative. The first epoch contributed 84% of predicted schedule-dependent variation. These findings motivate the following decomposition. No further model updates or new orders.

For a tuple exposure at step t, keep its initial gradient, original time and evaluation query. Compute only row t of the optimizer response. For each of the other four schedules used as a donor, evaluate these row-specific substitutions, averaging sensitivities before assigning scores.

1. Restore only the actual gradient of batch t to the donor schedule. If this restores the explanatory power, the immediate batch carries the key information.
2. Replace only batch t in the actual schedule with the donor batch. This preserves the other steps, including the other three exposures of the tuple. If this works better, other steps carry more information.
3. In the first calculation, approximate the actual batch by its narrow and wide counts times the corresponding mean gradients. This tests whether knowing only baseline composition suffices.
4. Instead reconstruct batch t by projecting its gradient onto the global mean training gradient. This keeps a single scalar per batch.

These are derivative diagnostics. Row-wise hybrid schedules can duplicate or omit examples and are not interventions on actual training. Use interaction recovery and per-query ranks, and report epoch omission effects. Confirm that the result holds for differences between pairs of schedules, where the unknown stable component cancels. Check the first study's reported recovery after dropping each schedule. Summarize the evidence without tuning any model or sampler.
