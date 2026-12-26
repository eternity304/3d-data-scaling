"""Validate a complete paired pilot and apply the predeclared screens offline."""

import json
import math
import sys
from pathlib import Path


def summarize(payload: dict) -> dict:
    rows = {}
    for arm in payload["arms"]:
        seed, size = arm["seed"], arm["size"]
        if (seed, size) in rows or [c["step"] for c in arm["checks"]] != [0, 100, 500, 900, 1000]:
            raise ValueError("duplicate or incomplete arm")
        first, last = arm["checks"][0], arm["checks"][-1]
        point = last["score"]["point"]
        angle = last["score"]["angle"]
        rows[seed, size] = dict(
            initial=first["score"]["point"], train=last["train"]["point"],
            point=point, constant=arm["constant"]["point"], shifted=last["shift"]["point"],
            angle=angle, stationary=arm["constant"]["angle"], swapped=last["swapped"]["angle"],
            log_depth=last["score"]["log_depth"], translation=last["score"]["translation_rmse"])
        if not all(math.isfinite(v) for v in rows[seed, size].values()):
            raise ValueError("nonfinite metrics")
    seeds = (74001, 74002)
    if set(rows) != {(s, n) for s in seeds for n in (200, 2000)}:
        raise ValueError("expected the complete paired design")
    large = [rows[s, 2000] for s in seeds]
    return dict(
        point_pass=all(row["point"] < min(row["initial"], row["constant"], row["shifted"])
                       for row in large),
        camera_pass=all(row["angle"] < min(row["stationary"], row["swapped"]) for row in large),
        paired_reduction=[rows[s, 200]["point"]-rows[s, 2000]["point"] for s in seeds],
        arms={f"{s}-{n}": row for (s, n), row in rows.items()})


if __name__ == "__main__":
    print(json.dumps(summarize(json.loads(Path(sys.argv[1]).read_text())), indent=2))
