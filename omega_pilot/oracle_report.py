"""Reproduce the paired oracle summaries using NumPy only."""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

from .stage1_report import resample, summarize


def median(x):
    finite = x[np.isfinite(x)]
    return float(np.median(finite)) if len(finite) else None


def table(rows, moving):
    ok, rot, direction, _, depth, _, hit, pixels = rows.T
    solved = ok.astype(bool) & np.isfinite(rot)
    valid = solved.copy()
    if moving:
        valid &= np.isfinite(direction)
    success = valid & (rot <= 2)
    if moving:
        success &= direction <= 15
    return dict(success=float(success.mean()), failed=int((~valid).sum()),
                solver_failures=int((~solved).sum()), undefined=int((solved & ~valid).sum()),
                rotation=median(rot[solved]), direction=median(direction[valid]) if moving else None,
                depth10=float(np.nan_to_num(depth).mean()) if moving else None,
                hit=float(hit.mean()), pixels=float(pixels.mean())), success


def report(folder: Path):
    phase = (folder/"grid.json").exists()
    original = folder.parent/"oracle-28524" if phase else folder
    record = json.loads((original/"design.json").read_text())
    source = original/"oracle.npz"
    if phase:
        original_methods = record["methods"]
        config = json.loads((folder/"grid.json").read_text())
        if config["oracle_sha"] != record["sha256"] or hashlib.sha256(
                source.read_bytes()).hexdigest() != record["sha256"]:
            raise ValueError("changed reference")
        record.update(config)
        source = folder/"grid.npz"
    if hashlib.sha256(source.read_bytes()).hexdigest() != record["sha256"]:
        raise ValueError("changed observations")
    with np.load(source) as f:
        design, metrics = f["design"], f["metrics"]
    if phase:
        with np.load(original/"oracle.npz") as f:
            np.testing.assert_array_equal(f["design"], design)
            reference = f["metrics"]
    seeds = np.asarray(record["seeds"])
    expected = np.array([(seed, b, a, j) for seed in seeds for b in record["baseline"]
                         for a in record["turn"] for j in range(1, 4)])
    np.testing.assert_array_equal(design[:, :4], expected)
    if metrics.shape != (len(expected), len(record["methods"]), 8):
        raise ValueError("incomplete methods")
    b, t = design[:, 1], design[:, 2]
    groups = dict(primary=(b >= .16) & (t != 0), narrow=(b == .16) & (t != 0),
                  wide=(b == .72) & (t != 0), low=(b == .025) & (t != 0),
                  translation=(b > 0) & (t == 0), pure_turn=(b == 0) & (t != 0),
                  stationary=(b == 0) & (t == 0))
    result = {}
    draws = resample(seeds % 2)
    for name, mask in groups.items():
        success, rows = {}, {}
        for method, data in zip(record["methods"], metrics[mask].transpose(1, 0, 2), strict=True):
            stats, passed = table(data, bool(np.all(b[mask] > 0)))
            if not method.startswith("rays_") or not np.all(b[mask] > 0):
                stats.pop("depth10")
            rows[method] = stats
            success[method] = passed.reshape(len(seeds), -1).astype(float)
        if phase:
            for s in ("pnp", "rays"):
                _, baseline = table(reference[mask, original_methods.index(s+"_0")],
                                    bool(np.all(b[mask] > 0)))
                success[s+"_0"] = baseline.reshape(len(seeds), -1).astype(float)
        drop = {s: summarize(success[s+"_0"]-success[s+"_8"], draws) for s in ("pnp", "rays")}
        result[name] = dict(n=int(mask.sum()), identity=median(design[mask, 6]),
                            median_visible=median(design[mask, 4]), rows=rows, loss=drop)
    return result


if __name__ == "__main__":
    print(json.dumps(report(Path(sys.argv[1])), indent=2, allow_nan=False))
