"""CPU-only rendering, calibration interventions and observability checks."""

import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

from .drone_data import sha
from .factor_panel import CONDITIONS, DESIGN, PATCH, SEEDS, SIZE, clip, signed_gain
from .oracle_geometry import (degrees, direction_error, essential, pnp, quantize,
                              visible_pairs, wahba)

METHODS = ("exact", "pixel", "short", "long", "rays")
FIELDS = ("rotation", "direction", "gain")
GEOMETRY = ("visible", "median_shift", "median_parallax")


def estimate(pairs, anchor_f, support_f, *, pixel=False):
    """Unproject with the assumed anchor intrinsics and fit with the support intrinsics."""
    xyz = pairs.xyz.copy()
    xyz[:, :2] *= pairs.focal / np.asarray(anchor_f)
    dest = quantize(pairs.support, 1, SIZE) if pixel else pairs.support
    # Normalize anisotropic support focal lengths to a common pixel scale.
    dest = dest * (pairs.focal / np.asarray(support_f))
    return pnp(replace(pairs, xyz=xyz), dest)


def errors(solution, truth):
    if solution is None:
        return [np.nan]*3
    return [degrees(solution.rotation @ truth[:, :3].T),
            direction_error(solution.translation, truth[:, 3]),
            signed_gain(solution.rotation, truth[:, :3])]


def measure(scene, view, key):
    import cv2

    p = visible_pairs(scene, view, PATCH)
    truth = scene.poses[view]
    f = scene.focal
    travel = np.linalg.norm(truth[:, 3]) > 1e-10
    rays = p.xyz-truth[:, :3].T @ (-truth[:, 3])
    parallax = np.arctan2(np.linalg.norm(np.cross(p.xyz, rays), axis=1),
                          (p.xyz*rays).sum(1))
    shift = np.linalg.norm(p.support-p.anchor, axis=1)
    cv2.setRNGSeed(key)
    solutions = [estimate(p, f, f), estimate(p, f, f, pixel=True),
                 estimate(p, .8*f, .8*f), estimate(p, 1.2*f, 1.2*f),
                 essential(p, p.support, 0) if travel else wahba(p, p.support)]
    z = np.zeros((SIZE//PATCH)**2)
    z[p.ids] = p.xyz[:, 2]
    return ([len(p.ids), np.median(shift), np.rad2deg(np.median(parallax))],
            [errors(sol, truth) for sol in solutions], z)


def run(dest: Path):
    import cv2

    cv2.setNumThreads(1)
    files, geometry, stats, depths, poses = [], [], [], [], []
    for seed in SEEDS:
        for condition in CONDITIONS:
            scene, swap = clip(seed, *condition)
            rgb = np.rint(np.concatenate((scene.rgb, swap))*255).astype(np.uint8)
            if np.array_equal(rgb[1:4], rgb[4:]):
                raise ValueError("ineffective texture swap")
            path = dest/f"clip-{len(files):03}.npy"
            np.save(path, rgb)
            poses.append(scene.poses)
            for j in range(1, 4):
                g, s, z = measure(scene, j, 3*len(files)+j)
                geometry.append(g)
                stats.append(s)
                depths.append(z)
            files.append(dict(name=path.name, sha256=sha(path), condition=[seed, *condition]))
        print(seed, len(files), "paired clips", flush=True)
    path = dest/"geometry.npz"
    np.savez_compressed(path, design=DESIGN, poses=poses, geometry=geometry, errors=stats,
                        visible_z=depths)
    record = dict(size=SIZE, patch=PATCH, files=files, fields=FIELDS, geometry=GEOMETRY,
                  methods=METHODS, sha256=sha(path), numpy=np.__version__, opencv=cv2.__version__)
    (dest/"manifest.json").write_text(json.dumps(record, indent=2)+"\n")


if __name__ == "__main__":
    run(Path(sys.argv[1]))
