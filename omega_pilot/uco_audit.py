"""Check paired RGB-D archives and profile every ordered forward lag on CPU."""

import io
import json
import sys
import tarfile
from pathlib import Path

import cv2
import numpy as np

from .drone_data import sha
from .flow import describe, sample
from .uco_source import REV, SOURCE, UPSTREAM, scene_key, selected

LAGS = (1, 4, 16, 32)


def camera_tables(names, intrinsics, poses):
    n = len(names)
    if n <= max(LAGS) or len(set(names)) != n or any(
            Path(f).name != f or not f.endswith(".png") for f in names):
        raise ValueError("invalid frame names or length")
    if intrinsics.shape != (n, 3, 3) or poses.shape != (n, 3, 4):
        raise ValueError("camera indexing mismatch")
    if not np.isfinite(poses).all() or not np.isfinite(intrinsics).all():
        raise ValueError("nonfinite calibration")
    if (intrinsics[:, (0, 1), (0, 1)] <= 0).any():
        raise ValueError("invalid focal lengths")
    np.testing.assert_allclose(intrinsics[:, 2], np.tile([0, 0, 1], (n, 1)), atol=1e-6)
    r = poses[:, :, :3]
    np.testing.assert_allclose(np.linalg.det(r), 1., atol=1e-4)
    np.testing.assert_allclose(r @ r.transpose(0, 2, 1), np.tile(np.eye(3), (n, 1, 1)), atol=1e-4)


def audit_scene(path: Path) -> dict:
    """Read regular members in memory. Never extract paths from an archive."""
    with tarfile.open(path, mode="r:") as archive:
        members = archive.getmembers()
        if len({m.name for m in members}) != len(members):
            raise ValueError("duplicate member")

        def read(name):
            member = archive.getmember(f"{path.stem}/{name}")
            if not member.isfile() or member.size > 32*1024**2:
                raise ValueError("expected bounded file")
            return archive.extractfile(member).read()

        def image(name):
            return cv2.imdecode(np.frombuffer(read(name), dtype=np.uint8), cv2.IMREAD_UNCHANGED)

        names = json.loads(read("image_names.json"))
        k, p = (np.load(io.BytesIO(read(f"{s}.npy")), allow_pickle=False).astype(float)
                for s in ("intrinsics", "cam_from_worlds"))
        camera_tables(names, k, p)
        anchors, frames, pairs = {}, [], []
        for j, name in enumerate(names):
            rgb = image("images/"+name)
            z = image(f"depths/{Path(name).stem}.exr")
            if (z is None or z.ndim != 2 or z.dtype.kind != "f" or rgb is None
                    or rgb.shape != (*z.shape, 3) or rgb.dtype != np.uint8):
                raise ValueError("RGB-D format mismatch")
            if not np.isfinite(z).all() or z.min() < 0 or z.max() <= 0:
                raise ValueError("invalid z depth")
            if j and z.shape != shape:
                raise ValueError("changing raster size")
            shape = z.shape
            frames.append(dict(name=name, valid_fraction=float(np.count_nonzero(z)/z.size)))
            for lag in LAGS:
                if j >= lag:
                    row = describe(anchors[j-lag], rgb, z, k[j], p[j])
                    pairs.append(dict(anchor=j-lag, support=j, lag=lag, **row))
            anchors[j] = sample(rgb, z, k[j], p[j])
            anchors.pop(j-max(LAGS), None)
    return dict(shape=shape, frames=frames, pairs=pairs)


def main(root: Path, upstream: Path, dest: Path):
    cv2.setNumThreads(1)
    record = json.loads((root/"inventory.json").read_text())
    seq = upstream/"training/valid_seqs/uco3d.txt"
    valid = set(seq.read_text().splitlines())
    if (record["source"], record["revision"], record["upstream"], record["list_sha256"]) != (
            SOURCE, REV, UPSTREAM, sha(seq)):
        raise ValueError("source mismatch")
    scenes = {}
    for item in selected(record["candidates"]):
        key = item["key"]
        if key not in valid or key != scene_key(item["member"]):
            raise ValueError("unlisted scene")
        path = root/item["member"]
        if sha(path) != record["sha256"][key]:
            raise ValueError("unverified archive")
        scenes[key] = audit_scene(path)
        print(key, len(scenes[key]["frames"]), len(scenes[key]["pairs"]), flush=True)
    result = dict(inventory=record, numpy=np.__version__, opencv=cv2.__version__, scenes=scenes)
    (dest/"audit.json").write_text(json.dumps(result, allow_nan=False)+"\n")


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
