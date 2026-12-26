"""Acquire just the RGB and camera files of the released ETH3D pose panel."""

import hashlib
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np


REFERENCE = ("courtyard", "office", "pipes")


def target_digest(poses: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(poses, dtype="<f8").tobytes()).hexdigest()

REVISION = "64154bdca815ef7712f5f2621e231bac7dc99d59"
FRAME_HASH = "4fd3b6f28fe644b8c2d40d5505bd04651420880cd212d721c758f887332e50d5"
MIRROR = "https://huggingface.co/datasets/Livioni/eth3d_omnivggt"
UPSTREAM = "48b23c8ce72c9a8fcf987f0d7f43d8e4870759f6"


def digest(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def frame_map(upstream: Path) -> dict:
    path = upstream / "eval/frames/eth3d.json"
    if digest(path) != FRAME_HASH:
        raise ValueError("unexpected frame list")
    frames = json.loads(path.read_text())
    return {name: frames[name] for name in REFERENCE}


def fetch(path: Path, name: str) -> Path:
    """Download a pinned public file with retry and atomic completion."""
    dst = path/name
    if not dst.exists():
        dst.parent.mkdir(parents=True, exist_ok=True)
        part = dst.with_suffix(dst.suffix+".part")
        subprocess.run(["curl", "-fsSL", "--retry", "3", "--max-time", "120",
                        "--proto", "=https", "-o", str(part),
                        f"{MIRROR}/resolve/{REVISION}/{name}"], check=True)
        part.replace(dst)
    return dst


def ordered_names(distorted: dict, undistorted: dict, indices: list[int]) -> list[str]:
    """Follow eval/prepare.py's sorted intersection before applying frame IDs."""
    names = sorted((name for name in undistorted
                    if f"dslr_images/{Path(name).stem}.JPG" in distorted),
                   key=lambda name: Path(name).stem)
    if len(set(indices)) != len(indices) or min(indices) < 0 or max(indices) >= len(names):
        raise ValueError("incomplete calibration")
    return [names[i] for i in indices]


def prepare_panel(upstream: Path, root: Path) -> None:
    from PIL import Image
    from eval import prepare

    if (upstream / "eval/prepare.py").resolve() != Path(prepare.__file__).resolve():
        raise ValueError("wrong preparation module")
    if prepare.ETH3D_HF_REVISION != REVISION:
        raise ValueError("unexpected mirror revision")
    panel = dict(revision=REVISION, upstream=UPSTREAM, frame_hash=FRAME_HASH, scenes={})
    panel["targets"] = {}
    files = []
    for scene, indices in frame_map(upstream).items():
        calib = [f"{scene}/dslr_calibration_{kind}/{file}.txt"
                 for kind in ("jpg", "undistorted") for file in ("images", "cameras")]
        files.extend(calib)
    with ThreadPoolExecutor(max_workers=4) as workers:
        paths = list(workers.map(lambda name: fetch(root, name), files))
        panel["calibration"] = {str(p.relative_to(root)): digest(p) for p in paths}
        for scene, indices in frame_map(upstream).items():
            raw = root / scene
            source = raw / "dslr_calibration_undistorted"
            undistorted = prepare._read_colmap_images(source / "images.txt")
            distorted = prepare._read_colmap_images(raw / "dslr_calibration_jpg/images.txt")
            cameras = prepare._read_colmap_cameras(source / "cameras.txt")
            names = ordered_names(distorted, undistorted, indices)
            images = [f"{scene}/images/dslr_images_undistorted/{Path(n).stem}.JPG" for n in names]
            rows = []
            for idx, name, path in zip(indices, names, workers.map(lambda f: fetch(root, f), images),
                                       strict=True):
                record = undistorted[name]
                camera = cameras[record["camera_id"]]
                with Image.open(path) as image:
                    if image.size != (camera.width, camera.height) or image.format != "JPEG":
                        raise ValueError(f"image calibration mismatch {path}")
                    image.verify()
                pose = record["extrinsic"]
                np.testing.assert_allclose(pose[:3, :3] @ pose[:3, :3].T, np.eye(3), atol=1e-5)
                rows.append(dict(index=idx, image=str(path.relative_to(root)), sha256=digest(path),
                                 size=[camera.width, camera.height]))
            panel["scenes"][scene] = rows
            poses = np.stack([undistorted[n]["extrinsic"] for n in names])
            panel["targets"][scene] = target_digest(poses)
            np.savez_compressed(raw / "targets.npz", poses=poses,
                                names=np.array([Path(n).name for n in names]))
            print(f"{scene}: {len(rows)} calibrated frames", flush=True)
    content = json.dumps(panel, indent=2, allow_nan=False) + "\n"
    manifest = root / "reference.json"
    if manifest.exists() and manifest.read_text() != content:
        raise ValueError("changed benchmark inputs")
    manifest.write_text(content)


if __name__ == "__main__":
    prepare_panel(Path(sys.argv[1]), Path(sys.argv[2]))
