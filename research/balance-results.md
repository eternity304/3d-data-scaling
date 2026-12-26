# Motion-balanced batches on Trillium

26 December 2026 · [Locked protocol](balance-protocol.md) · [Analysis](balance-1656048/summary.json) · [Training record](balance-1656048/training.json) · [Data hashes](balance-1656048/data/seal.json)

**Do not adopt motion-balanced batches for camera learning on this evidence.** The 417,352-parameter proxy predicted about 0.14° of motion when the true mean was 4.81°. Both policies learned to reduce 3D point error. Neither consistently recovered camera motion.

![Paired pass counts, rotation magnitude and point error](balance-1656048/balance.svg)

## What changed

We trained from random initialization on Trillium GPU. The random and balanced runs shared initialization within seed, 2,000 layouts, both motion alternatives per layout, the layout at each optimizer step and exactly five uses of every clip. The balanced schedule placed ten reinforcing and ten opposing clips in each batch. Random batches varied by about 2.25 clips in either direction (standard deviation). Balancing changed 8.70–9.21% of individual slots. Each arm received 1,000 updates and 5.12 million patch tokens. This experiment does not estimate the value of increasing the overall frequency of one motion regime.

## Camera results

Each run used the same 1,024 held-out synthetic clips from 32 new layouts. Success requires rotation error ≤2° and signed translation-direction error ≤15°. There were no undefined directions. The pass counts below refer to the 3,072 anchor–support pairs per run. The four seeds are the training replicates.

| Seed | Random joint passes | Balanced joint passes | Difference | Both policies beat both rotation controls |
|---|---:|---:|---:|---|
| 81001 | 4 | 6 | +2 | No |
| 81002 | 4 | 5 | +1 | No |
| 81003 | 1 | 1 | 0 | Yes |
| 81004 | 8 | 7 | −1 | No |

| Final mean | Random | Balanced |
|---|---:|---:|
| Joint success | 0.138% | 0.155% |
| Translation direction success | 0.944% | 0.977% |
| Rotation success | 24.390% | 24.308% |
| Mean rotation error | 4.81344° | 4.81346° |
| Mean error after shuffling support images | 4.81440° | 4.81427° |
| Predicted turn magnitude | 0.136° | 0.138° |
| Point error | 0.195388 | 0.195169 |

The primary difference was **+0.016 percentage points** (95% interval −0.057 to +0.082). We paired measurements within seed and layout, averaged over seeds, then bootstrapped entire layouts 5,000 times within travel axis. This describes uncertainty across layouts conditional on the four seeds. Repeated observations of the same views are dependent.

A camera fixed at the anchor yields 4.81285° mean rotation error. Only seed 81003 beat that value and its own shuffled-view error in both policies. Balancing also lowered mean rotation success slightly. The prespecified advancement criteria failed. In both motion regimes translation accuracy stayed around 1%. These results cannot establish which motion regime would teach a camera-capable model more.

## Point learning and interpretation

Point error fell from 0.47523 at initialization to about 0.195 in both policies. Balancing reduced it by 0.000218 on average (about 0.11%) and improved all four point estimates. This was a secondary outcome. Shuffling support images increased final point error to 0.29838 and 0.29824. Because that control changes the correspondence between input frames and their own point targets, it cannot establish useful cross-view reasoning by itself.

This proxy differs in capacity, resolution and evaluation scenes from the [original VGGT-Ω reference](reversal-results.md). Avoid treating their scores as a controlled model comparison. The next useful experiment is a small matched camera-learning check on Trillium. First establish that the proxy can fit a few opposite motions of the same layout under the current objective. Then compare with explicit camera supervision on the same inputs before considering larger sampling studies. Keep camera attribution on hold.

## Provenance and replay

Job 1656048 ran under def-lindell in the Trillium GPU debug partition on one H100 (80 GB), revision 0da749d. Slurm recorded 154 seconds (0.0428 GPU-hours), including checks and data preparation. All eight arms completed. We verified both data files, saved schedules, labels, predictions and all 40 model and optimizer state hashes. Scratch contains the originals under runs/balance-1656048. The [compact layout measurements](balance-1656048/layouts.npz) include both policies and every checkpoint, followed by the shuffled-support control. No external image data or pretrained weights entered training.

From the project clone on Trillium, regenerate the measurements from scratch outputs or replay just the compact archive. These commands perform offline scoring only.

```bash
source scripts/cluster-env.sh
module load StdEnv/2023 python/3.11.5 cuda/12.9
source "$GEOMETRY_ROOT/venv/bin/activate"
root="$GEOMETRY_ROOT/runs/balance-1656048"
python3 -B -m omega_pilot.balance_report "$root" "$root/replay.npz" > "$root/replay.json"
python3 -B -m omega_pilot.balance_report research/balance-1656048
```
