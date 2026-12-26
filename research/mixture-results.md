# Earlier camera diagnostics

The [mixed-motion test](mixture-protocol.md) and [reverse-training comparison](reciprocal-protocol.md) preceded the move to the [LLM reference protocol](tda-results.md). These exploratory assignment tests use existing synthetic scenes and the rotation projection. They do not measure per-query deletion effects.

- Correct motion weights reduced pairwise excess error by 0.00006252° over equal weights. All six pools improved. The mean missed the 0.0001° screen. In the eight-way task the saving was 0.00009410°. Four scenes met the exploratory query-budget screen. See the [measurements](mixture-summary.json).
- Changing the training path reversed which evaluation path was more sensitive to the assignment in five of six pools. With eight scoring scenes per source, partner-scene excess exceeded paired training-scene excess by 0.00002076° on average. See the [controls](reciprocal-summary.json).
- An independent cost calculation reproduced the primary gain to within 10⁻¹⁵ degrees. The two replay scripts agreed exactly on the shared redirected outcomes. No GPU jobs were used.

CPU code revisions bcae6c8 and cd54806. Inputs are runs/regimes-28370 and runs/motion-28374 under the scratch root. Raw outputs are under runs/mixture.72wVb32q in replay and reverse. Run omega_pilot.mixture_analysis or omega_pilot.reciprocal_analysis with the respective directory as argument to regenerate the summaries. The proposed [mixed-training study](diversity-protocol.md) was deferred without running it.
