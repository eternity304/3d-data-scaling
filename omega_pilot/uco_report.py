"""Summarize and check the compact motion audit without the source images."""

import json
import sys
from pathlib import Path

import numpy as np

from .uco_audit import LAGS
from .uco_source import REV, SOURCE, UPSTREAM, selected


def summarize(pairs: list[dict]) -> dict:
    good = [p for p in pairs if p["usable"]]
    signed = [p["rho"] for p in good if p["rho"] is not None]
    fields = ("parallax_deg", "visibility", "rotation_deg", "translation_strength",
              "displacement", "rgb_mae", "unwarped_mae")
    medians = {k: float(np.median([p[k] for p in good])) if good else None for k in fields}
    medians["rho"] = float(np.median(signed)) if signed else None
    return dict(pairs=len(pairs), usable=len(good), signed=len(signed),
                opposing=sum(r < 0 for r in signed), reinforcing=sum(r > 0 for r in signed),
                better_rgb=sum(p["rgb_mae"] < p["unwarped_mae"] for p in good), medians=medians)


def report(data: dict) -> dict:
    inv, scenes = data["inventory"], data["scenes"]
    if (inv["source"], inv["revision"], inv["upstream"]) != (SOURCE, REV, UPSTREAM):
        raise ValueError("wrong source")
    if set(scenes) != set(inv["sha256"]) or set(scenes) != {s["key"] for s in selected(inv["candidates"])}:
        raise ValueError("mismatched selection")
    all_pairs, results = [], {}
    for name, scene in scenes.items():
        n = len(scene["frames"])
        expected = [(i-lag, i, lag) for i in range(n) for lag in LAGS if i >= lag]
        pairs = scene["pairs"]
        if [(p["anchor"], p["support"], p["lag"]) for p in pairs] != expected:
            raise ValueError("missing or reordered pairs")
        for p in pairs:
            if not 0 <= p["matches"] <= p["valid"] <= p["samples"] or p["usable"] != (p["matches"] >= 32):
                raise ValueError("invalid support")
            if p["usable"] and p["rho"] is not None and not -1 <= p["rho"] <= 1:
                raise ValueError("invalid alignment")
        results[name] = dict(frames=n, **summarize(pairs))
        all_pairs.extend(pairs)
    return dict(total=summarize(all_pairs), scenes=results,
                lags={str(k): summarize([p for p in all_pairs if p["lag"] == k]) for k in LAGS},
                small_turn=summarize([p for p in all_pairs if p["rotation_deg"] <= 10]))


if __name__ == "__main__":
    print(json.dumps(report(json.loads(Path(sys.argv[1]).read_text())), indent=2, allow_nan=False))
