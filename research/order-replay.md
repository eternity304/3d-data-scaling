# Reproduce the order diagnosis

26 December 2026 · [Findings](order-results.md) · [Protocols](order-protocol.md) · [Batch controls](order-followup.md) · [Interventions](order-intervention.md)

Run in the repository root with Python 3.11 and NumPy 1.26.4. No model access is required for the following checks. The [input bank](tda) records permutations, removals and measurements from jobs 28378 and 28380. The [control archive](order-28394) contains three additional arrays with axes order, removal set and query. Orders 43–47 use all 100 original three-ID removal sets. The scoring seed 42 is excluded from the held-out analysis.

```bash
set -e
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
dest=$(mktemp -d)
out=research/order-28394
python3 -B -m omega_pilot.order_panel research/tda > "$dest/omega.json"
python3 -B -m omega_pilot.order_exposure research/tda > "$dest/exposure.json"
python3 -B -m omega_pilot.order_effects research/tda "$out/effects.npz" > "$dest/effects.json"
python3 -B -m omega_pilot.order_figure research/tda "$out/effects.npz" > "$dest/cancellation.svg"
for f in exposure.json effects.json cancellation.svg; do cmp "$out/$f" "$dest/$f"; done
python3 -B -m unittest discover -s tests -p 'test_order*.py' -v
```

For the public comparison and frozen gradient calculations use the [pilot environment](reproduce.md) with the pinned upstream PYTHONPATH, private scratch cache and [verified GPT-2 files](bergson-reference.json). With the same environment, the following commands reproduce the remaining artifacts. They make no training updates.

```bash
source scripts/cluster-env.sh
cache="$GEOMETRY_ROOT/runs/regimes-28370"
python3 -B -m omega_pilot.order_panel research/tda --bergson "$GEOMETRY_ROOT/datasets/bergson-a9917de8" > "$dest/panel.json"
python3 -B -m omega_pilot.order_diagnostic research/tda "$cache" > "$dest/diagnostic.json"
python3 -B -m omega_pilot.order_context research/tda "$cache" > "$dest/context.json"
for f in panel.json diagnostic.json context.json; do cmp "$out/$f" "$dest/$f"; done
```

Expect small numerical differences across BLAS implementations. The tests check the derivative against PyTorch autograd, validate each hybrid row against a whole recomputation and independently reconstruct recovery by subtracting every pair of orders.

## Run record

- Audit plan 14a3a61, analysis 0410164, finite-control design and code bb34e66. [Extraction revision](order-28394/revision.txt), [modules](order-28394/modules.txt), [packages](order-28394/packages.txt), [control agreement](order-28394/checks.json). Model features and weights remain in private scratch.
- [CPU script](../scripts/order.sbatch) used the original regime cache. Slurm job 28394 completed on def-jacobson with exit 0, one core, 4 GiB, 23 seconds and no GPU. Billing 1521 × 23 = 34,983 weighted seconds before decay. Private output is runs/order-28394 under the scratch root. Do not rerun for normal analysis.
- The 500 full-removal controls check previous measurements. The 1,500 additional finite controls use the identical schedules and masks under three different update rules. These controls do not add independent training seeds.
- The archive contains no training images, model parameters, optimizer states or hidden features.
