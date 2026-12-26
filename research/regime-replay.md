# Reproduce the prospective camera study

Start with the [locked protocol](regime-protocol.md). The archive stores measurements, hashes, and the initial Git revision. Model weights and activation caches stay in private scratch.

## Check the report on CPU

At the clone root, with standard Python 3.11, run

```bash
python3 -B -m omega_pilot.regime_analysis research/regimes-28370
```

The summary reads predictions.jsonl and outcomes.jsonl. Lines correspond to the pool and processing order. Each line contains 48 arms, alternating the sampled assignment and its complement. Each evaluation vector has 16 angles in degrees, narrow then wide for each of eight scenes. Input IDs, focal lengths and RGB hashes are in the matching pool manifest. The four forecast vectors have one scalar per arm. Matching switches between the saved narrow and wide scores. Random choice is the exact expectation over both arms.

## Replay from private caches

Use the [existing pilot environment](reproduce.md) with its upstream PYTHONPATH. The commands below use a new output directory and a single CPU thread. They require no scheduler submission.

```bash
cache="$GEOMETRY_ROOT/runs/regimes-28370"
dest=$(mktemp -d "$GEOMETRY_ROOT/runs/regime-replay.XXXXXXXX")
python -B -m omega_pilot.regime_run "$cache" "$dest"
python -B -m omega_pilot.regime_analysis "$dest"
cmp "$dest/predictions.jsonl" research/regimes-28370/predictions.jsonl
cmp "$dest/outcomes.jsonl" research/regimes-28370/outcomes.jsonl
```

Cross-machine floating-point differences can affect exact file comparisons. If one fails, inspect numerical discrepancies before pooling observations. The program deliberately refuses to overwrite existing predictions and outcomes.

## Reconstruct only if the caches are unavailable

Follow [the model setup](reproduce.md) and check fair share first. The extraction script scripts/regimes.sbatch runs from the project clone with the def-jacobson account. It uses the official 416 reproduction checkpoint and the same procedural renderer as the first pilot. CPU workers render query pairs, and one GPU produces all 512 feature sets. Slurm writes private outputs to runs/regimes-JOBID under the scratch root. Verify complete.json and the manifests before CPU replay. Exact reruns do not create independent observations.

For the exploratory checks, run the following in the same environment. Both programs reuse the archived outcomes and CPU caches.

```bash
python -B -m omega_pilot.query_budget "$cache" research/regimes-28370
python -B -m omega_pilot.reference_control "$cache" research/regimes-28370
```
