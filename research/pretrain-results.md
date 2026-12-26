# End-to-end pilot • Point prediction improves, camera recovery fails

26 December 2026. [Protocol](pretrain-protocol.md) and [raw measurements](pretrain-28447.json). Both runs at 2000 scenes beat their paired 200-scene runs at matched exposure of 20,000 clips per run. Mean development point error fell from 0.22903 to 0.17955 (21.6%). Both 2000-scene runs beat initialization, the training-mean baseline and mismatched scenes. Neither beat stationary cameras on rotation. The result supports further study of point prediction on this simulator. There is no evidence here for scaling to real camera attribution.

| Seed | Scenes | Train point | Score point | Constant point | Shifted point | Score rotation | Swapped rotation |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 74001 | 200 | .09387 | .22780 | .37170 | .47231 | 5.472° | 5.196° |
| 74001 | 2000 | .17436 | .17942 | .37154 | .45422 | 4.155° | 4.154° |
| 74002 | 200 | .09541 | .23025 | .37170 | .47294 | 5.742° | 5.530° |
| 74002 | 2000 | .17485 | .17968 | .37154 | .45251 | 4.156° | 4.160° |

The stationary rotation reference was 4.152°. The 200-scene models reduced training rotation to 2.18° and 2.03° while increasing score error. Their score point errors at step 500 were already lower than at 1000. The 2000-scene models reduced mean score log-depth MAE from the paired smaller models' 0.1934 to 0.1585. Two seeds and one synthetic family cannot establish a scaling law. The 128 validation clips and all real data were excluded.

## Reproduction and cost

Run `python3 -B -m omega_pilot.pretrain_report research/pretrain-28447.json` for both decision rules. Private scratch runs/pretrain-data-28445 at ce5a810 and runs/pretrain-28447 at 9beac2e store the generated clips, states, orders and environment. The training run used PyTorch 2.10.0, CUDA 12.9, no pretrained weights. Slurm def-jacobson charged 19 CPU seconds at 1521 and 88 B200 seconds at 21300, or 1,903,299 weighted seconds before decay. The user subsequently restricted all from-scratch training to Trillium. Never rerun the training job on Tidewater.

## Exploratory diagnostic

For each frozen final checkpoint, replay the score data on CPU, require agreement within 0.0001 point units, replace predicted motion with stationary and true motion separately and replace depth with true depth. Isolate each component by giving the other components ground truth. For an additional depth control repeat each image four times and take its anchor depth. This disrupts cross-view context but also changes the input distribution. Use only score data. No parameter updates or TDA method selection.


[Per-clip audit](pretrain-audit-28451.json). Job 28451 at 593c50b used one CPU for 24 seconds under def-jacobson (36,504 weighted seconds). Maximum absolute CPU versus GPU point difference 0.00000136. No new optimizer steps. Values below average the two final checkpoints at each size on the same 128 score scenes.

| Intervention | 200 | 2000 |
| --- | ---: | ---: |
| Unchanged | .22903 | .17955 |
| Replace motion with identity and zero translation | .20814 | .17951 |
| Supply true rotation and translation | .17743 | .14612 |
| Supply true depth | .10848 | .07610 |
| Only depth predicted, true camera and focal | .16741 | .13902 |
| Only depth predicted, each view repeated four times | .17404 | .14053 |
| Only motion predicted, true depth and focal | .09754 | .06644 |

**The larger data arm largely predicts stationary cameras.** Mean predicted angular displacement fell from 3.367° to 0.193° against true 4.152°. Replacing motion with zero helps the smaller arm and leaves the larger one nearly unchanged. Holding camera and focal correct, depth error improves with more distinct scenes even when each view is repeated. Repetition costs only 0.00151 in the larger arm. These interventions are nonlinear and differences cannot be added. A plausible explanation is reliance on single-view depth cues and a motion prior. The pilot does not demonstrate reliable cross-view correspondence.

Before spending on pretraining for camera attribution, require a proxy that beats stationary cameras, genuinely needs its other views and transfers across scenes. A useful next control is a matched scene with a fixed anchor and two known opposite motions. Compare the sign and magnitude of the predicted change while keeping texture and intrinsics fixed. Use new procedural development seeds and frozen weights. Keep final validation closed.
