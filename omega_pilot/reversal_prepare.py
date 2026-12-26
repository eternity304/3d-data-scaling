"""CPU rendering and observability checks for paired travel reversals."""

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from .drone_data import sha
from .factor_prepare import errors
from .oracle_geometry import pnp, visible_pairs
from .reversal_panel import ARMS, DESIGN, GROUPS, SEEDS, SIZES, comparable, depth_scale, geometry, views


def prepare_layout(args):
    import cv2
    cv2.setNumThreads(1)
    seed, dest = args
    frames, rows = {s: [] for s in SIZES}, []
    for group in GROUPS:
        travel = group[-1]
        scale = depth_scale(seed, group)
        anchors = {}
        for turn, factor in ((-travel, 1.), (travel, 1.), (-travel, scale)):
            geom, oracle = [], []
            for side in SIZES:
                v = views(seed, *group, turn, side, factor)
                rgb = np.rint(v.rgb*255).astype(np.uint8)
                np.testing.assert_array_equal(anchors.setdefault(side, rgb[0]), rgb[0])
                frames[side].append(rgb)
                geom.append(geometry(v, 16))
                pairs = [visible_pairs(v, j, 16) for j in range(1, 4)]
                oracle.append([errors(pnp(p, p.support), v.poses[j])
                               for j, p in enumerate(pairs, 1)])
            rows.append((factor, v.poses, geom, oracle))
    files = []
    for side in SIZES:
        path = dest/f"{seed}-{side}.npy"
        np.save(path, frames[side])
        files.append(dict(name=path.name, sha256=sha(path)))
    return rows, files


def assess(z):
    np.testing.assert_array_equal(z["design"], DESIGN)
    n = len(SEEDS)
    g = z["geometry"].reshape(n, len(GROUPS), len(ARMS), 2, 3, 3)
    e = z["oracle"].reshape(g.shape)
    poses = z["poses"].reshape(n, len(GROUPS), len(ARMS), 4, 3, 4)
    np.testing.assert_allclose(poses[:, :, 0], poses[:, :, 2], atol=1e-10)
    passed = (e[..., 0] <= 2) & (e[..., 1] <= 15)
    coverage = comparable(g)
    minimum = (g[..., 0] * np.array([26**2, 32**2])[:, None]).min()
    return dict(eligible=bool(np.isfinite(g).all() and minimum >= 32 and passed.all()),
                total=passed.size, passed=int(passed.sum()), min_visible=int(round(minimum)),
                control_pairs=coverage.size, matched_layouts=int(coverage.any((1, 2)).sum()),
                matched={str(k): int(comparable(g, k).sum()) for k in (5, 10, 20)},
                arms={key: g[:, :, i].mean((0, 1, 2, 3)).tolist() for i, key in enumerate(ARMS)})


def load_bank(root, *, clips=False):
    record = json.loads((root/"manifest.json").read_text())
    if record["sha256"] != sha(root/"geometry.npz") or record["arms"] != list(ARMS):
        raise ValueError("unexpected geometry or labels")
    names = [f"{seed}-{side}.npy" for seed in SEEDS for side in SIZES]
    if [r["name"] for r in record["files"]] != names:
        raise ValueError("missing or reordered clips")
    if clips:
        for r in record["files"]:
            if sha(root/r["name"]) != r["sha256"]:
                raise ValueError("input checksum mismatch")
    with np.load(root/"geometry.npz") as data:
        bank = dict(data)
    if assess(bank) != record["checks"]:
        raise ValueError("panel checks changed")
    return bank


def run(dest):
    files, rows = [], []
    with ProcessPoolExecutor(max_workers=2) as pool:
        for seed, (part, clips) in zip(SEEDS, pool.map(prepare_layout, [(s, dest) for s in SEEDS]),
                                        strict=True):
            rows.extend(part)
            files.extend(clips)
            print(seed, len(rows), flush=True)
    fields = dict(zip(("scale", "poses", "geometry", "oracle"), map(np.array, zip(*rows)), strict=True))
    path = dest/"geometry.npz"
    fields["design"] = DESIGN
    np.savez_compressed(path, **fields)
    checks = assess(fields)
    record = dict(checks=checks, files=files, sha256=sha(path), arms=ARMS, sizes=SIZES,
                  columns=["seed", "baseline", "magnitude", "lens", "travel", "arm"],
                  geometry=["visibility", "shift416", "parallax_deg"],
                  oracle=["rotation", "direction", "gain"])
    (dest/"manifest.json").write_text(json.dumps(record, indent=2)+"\n")
    print(checks)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
