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
