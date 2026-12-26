"""Build calibrated pinhole crops and world-to-camera rotations in manifest order."""

import json
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image

from .drone_data import ROLES, records, sample, sha

MANIFEST = Path(__file__).resolve().parents[1]/"research/drone-manifest.json"
WIDTH, HEIGHT, FOCAL = 480, 368, 396.


def rotation(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q
    cross = np.array([[0., -z, y], [z, 0., -x], [-y, x, 0.]])
    return np.eye(3) + 2 * (w * cross + cross @ cross)


def cameras(path: Path) -> dict[int, tuple]:
    result = {}
    for line in path.read_text().splitlines():
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if parts[1:4] != ["FULL_OPENCV", "4096", "3072"] or len(parts) != 16:
            raise ValueError("unexpected calibration")
        result[int(parts[0])] = tuple(map(float, parts[4:]))
    return result


@lru_cache(maxsize=4)
def rectification(params: tuple) -> tuple:
    import cv2

    fx, fy, cx, cy, *distortion = params
    # COLMAP corner origin to OpenCV pixel centers after 1/4 JPEG decoding.
    source = np.array([[fx/4, 0, cx/4-.5], [0, fy/4, cy/4-.5], [0, 0, 1.]])
    target = np.array([[FOCAL, 0, (WIDTH-1)/2], [0, FOCAL, (HEIGHT-1)/2], [0, 0, 1.]])
    maps = cv2.initUndistortRectifyMap(source, np.array(distortion), None, target,
                                       (WIDTH, HEIGHT), cv2.CV_32FC1)
    for grid, bound in zip(maps, (1024, 768)):
        if not (0 <= grid.min() and grid.max() < bound-1):
            raise ValueError("crop would include padded pixels")
    return maps


def crop(path: Path, params: tuple) -> np.ndarray:
    import cv2

    with Image.open(path) as image:
        image.draft("RGB", (1024, 768))
        if image.size != (1024, 768) or image.mode != "RGB":
            raise ValueError("unexpected JPEG decode")
        return cv2.remap(np.asarray(image), *rectification(params), cv2.INTER_LINEAR)


def prepare(root: Path, dest: Path) -> None:
    import cv2

    cv2.setNumThreads(1)
    manifest = json.loads(MANIFEST.read_text())
    if sha(root/"manifest.json") != sha(MANIFEST):
        raise ValueError("cache manifest differs from committed split")
    seal = {"manifest": sha(MANIFEST), "opencv": cv2.__version__, "files": {}}
    for site, (role, count) in ROLES.items():
        info = manifest[site]
        for name, expected in info["calibration"].items():
            if sha(root/site/name) != expected:
                raise ValueError("changed calibration")
        frames = records(root, site)
        params = cameras(root/site/"cameras.txt")
        for i, (block, drawn) in enumerate(zip(info["blocks"], sample(root, site), strict=True)):
            if block["names"] != drawn["names"] or block["group"] != drawn["group"]:
                raise ValueError("split drift")
            images, rotations = [], []
            for name in block["names"]:
                path = root/site/name
                if sha(path) != info["files"][name]["sha256"]:
                    raise ValueError("photo hash mismatch")
                _, q, camera = frames[name]
                images.append(crop(path, params[camera]))
                rotations.append(rotation(q))
            file = dest/f"{role}-{i:03}.npz"
            np.savez(file, rgb=np.stack(images).transpose(0, 3, 1, 2), rotations=rotations)
            seal["files"][file.name] = sha(file)
        print(role, count, "clips prepared", flush=True)
    (dest/"seal.json").write_text(json.dumps(seal, indent=2)+"\n")


if __name__ == "__main__":
    prepare(*map(Path, sys.argv[1:]))
