"""Summarize a development reference. No access to the other ten scenes."""

import json
import sys
from pathlib import Path

import numpy as np

from .eth3d_benchmark import REFERENCE, digest
from .selection import RANDOM_COUNT, SEEDS
from .specificity import METHODS

DRAWS = 10000
COMPARATORS = ("random", "geometry", "activation", "frozen", "initial")


def summarize(archive: Path) -> dict:
    audit = json.loads((archive/"audit.json").read_text())
    if digest(archive/"metrics.npz") != audit["scores"]:
        raise ValueError("metric archive changed")
    if digest(archive/"policies.json") != audit["policies"]:
        raise ValueError("policy file changed")
    plan = json.loads((archive/"policies.json").read_text())
    with np.load(archive/"metrics.npz") as data:
        np.testing.assert_array_equal(data["scenes"], REFERENCE)
        np.testing.assert_array_equal(data["seeds"], SEEDS)
        np.testing.assert_array_equal(data["policies"], list(plan["choices"]))
        columns = data["columns"].tolist()
        np.testing.assert_array_equal(columns, ["rotation", "translation", "AUC@3", "AUC@30", "rotation_so3"])
        values = data["values"]
        if values.shape != (len(REFERENCE), len(SEEDS), len(plan["choices"]), 5):
            raise ValueError("incomplete policy evaluation")
        rows = {m: values[:, :, i] for i, m in enumerate(plan["choices"])}
        for m in ("frozen", "initial"):
            rows[m] = np.broadcast_to(data[m][:, None], values.shape[:2] + (len(columns),))
    rows["random"] = np.mean([rows.pop(f"random_{i:02d}") for i in range(RANDOM_COUNT)], axis=0)
    if set(rows) != set(METHODS) | set(COMPARATORS) | {"wide", "narrow"}:
        raise ValueError("unexpected policies")
    rng = np.random.default_rng(19200)
    scenes = rng.integers(len(REFERENCE), size=(DRAWS, len(REFERENCE)))
    orders = rng.integers(len(SEEDS), size=(DRAWS, len(SEEDS)))

    def stats(row):
        return dict(zip(columns, row.tolist(), strict=True))

    def contrast(reference, selected):
        gap = reference[..., 0] - selected[..., 0]
        per_scene = gap.mean(1)
        corrected = reference[..., 4] - selected[..., 4]
        return dict(mean=float(gap.mean()), so3_mean=float(corrected.mean()), by_scene=dict(zip(REFERENCE, per_scene.tolist())),
                    scene_interval=np.quantile(per_scene[scenes].mean(1), [.025, .975]).tolist(),
                    order_interval=np.quantile(gap.mean(0)[orders].mean(1), [.025, .975]).tolist())

    report = {}
    for name, row in rows.items():
        if not np.isfinite(row).all():
            raise ValueError("nonfinite measurement")
        report[name] = dict(mean=stats(row.mean((0, 1))),
                            scenes={k: stats(x.mean(0)) for k, x in zip(REFERENCE, row, strict=True)},
                            advantage={k: contrast(rows[k], row) for k in COMPARATORS if k != name})
    return report


if __name__ == "__main__":
    print(json.dumps(summarize(Path(sys.argv[1])), indent=2, allow_nan=False))
