"""Small held-out ETH3D monocular control, read directly from its official archive."""

import hashlib
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image

from .scene import SceneViews

SHA256 = "cf6e2d74a606b021bb90d0426ad3fd651bf9efbc60220d7c462cf1c8836375ee"
WINDOWS = tuple(tuple(range(start, start + 12, 3)) for start in range(0, 96, 12))


def camera_at(track: np.ndarray, timestamp: float) -> np.ndarray:
    """Interpolate adjacent mocap samples and invert camera-to-world (xyzw)."""
    i = int(np.searchsorted(track[:, 0], timestamp))
    if not 0 < i < len(track):
        raise ValueError("unbracketed frame")
    a, b = track[i-1:i+1]
    gap = b[0] - a[0]
    if not 0 < gap <= 0.011:
        raise ValueError("missing mocap sample")
    t = (timestamp - a[0]) / gap
    center = (1-t)*a[1:4] + t*b[1:4]
    sign = -1 if a[4:] @ b[4:] < 0 else 1
    q = (1-t)*a[4:] + t*sign*b[4:]
    if not np.isfinite(q).all() or np.linalg.norm(q) < 1e-8:
        raise ValueError("invalid quaternion")
    x, y, z, w = q / np.linalg.norm(q)
    skew = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    rotation = np.eye(3) - 2*w*skew + 2*skew @ skew
    return np.column_stack((rotation, -rotation @ center))


def load_windows(path: Path, size: int) -> list[tuple[SceneViews, dict]]:
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != SHA256:
            raise ValueError("unexpected ETH3D archive")
    result = []
    with ZipFile(path) as archive:
        track = np.loadtxt(BytesIO(archive.read("cables_2/groundtruth.txt")))
        frames = archive.read("cables_2/rgb.txt").decode().splitlines()
        fx, fy, cx, cy = np.fromstring(archive.read("cables_2/calibration.txt"), sep=" ")
        if len(frames) != 98 or fx != fy:
            raise ValueError("unexpected ETH3D calibration or sequence length")
        # PIL crop coordinates reference pixel edges. Center the square on the optical axis.
        half = min(cx+0.5, cy+0.5, 739-cx-0.5, 458-cy-0.5)
        box = (cx+0.5-half, cy+0.5-half, cx+0.5+half, cy+0.5+half)
        for indices in WINDOWS:
            images, times = [], []
            for index in indices:
                stamp, filename = frames[index].split()
                times.append(float(stamp))
                with Image.open(BytesIO(archive.read("cables_2/" + filename))) as image:
                    if image.size != (739, 458) or image.mode != "RGB":
                        raise ValueError("unexpected ETH3D image")
                    patch = image.resize((size, size), Image.Resampling.BICUBIC, box=box)
                    images.append(np.asarray(patch, dtype=np.float32).transpose(2, 0, 1) / 255)
            poses = np.stack([camera_at(track, t) for t in times])
            # Zero means no valid depth. Only the rotation readout may be evaluated.
            scene = SceneViews(np.stack(images), np.zeros((4, size, size), np.float32),
                               poses, float(fx * size / (2*half)))
            result.append((scene, dict(role="evaluate", indices=indices, timestamps=times,
                                       focal=scene.focal, archive_sha256=SHA256,
                                       rgb=hashlib.sha256(scene.rgb.tobytes()).hexdigest())))
    return result
