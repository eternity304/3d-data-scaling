"""Separate minibatch sampling from AdamW scaling at equal step length."""

import json
import sys
from pathlib import Path

import numpy as np

from .dose_analysis import FIELDS, describe
from .eth3d_benchmark import digest
from .selection import SEEDS


def report(path: Path) -> dict:
    audit = json.loads((path/"audit.json").read_text())
    if digest(path/"directions.npz") != audit["digest"]:
        raise ValueError("direction archive changed")
    if tuple(audit["columns"]) != FIELDS[:-1] or tuple(audit["seeds"]) != SEEDS:
        raise ValueError("unexpected recipients or orders")
    mask = np.array([k.startswith("random_") for k in audit["policies"]])
    output = {}
    with np.load(path/"directions.npz") as data:
        for key in ("mini_raw", "mini_adam", "full_raw", "full_adam"):
            count = 1 if key.startswith("full") else len(SEEDS)
            values = data[key] - data["initial"]
            if values.shape != (count, 2, len(mask), 5) or not np.isfinite(values).all():
                raise ValueError("invalid controls")
            output[key] = {}
            for group, idx in (("random", mask), ("all", np.ones_like(mask))):
                row = dict(derivative=describe(data[key+"_slope"][:, idx]))
                for i, f in enumerate(audit["fractions"]):
                    row[str(f)] = describe(values[:, i][:, idx])
                output[key][group] = row
    return output


if __name__ == "__main__":
    print(json.dumps(report(Path(sys.argv[1])), indent=2, allow_nan=False))
