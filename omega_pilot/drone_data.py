"""Post-checkpoint DJI photos. Keep raw data and GPS in private scratch."""

import hashlib
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import numpy as np
from PIL import Image

SITES = {
    "mill": ("l2labs/abandoned-graffiti-mill-photogrammetry",
             "60900aac3fc89a52d1773e8792cde65860f77f1c", "20261011"),
    "survey": ("l2labs/plymouth-mn-residential-survey-photogrammetry",
               "fc41da34f2fb53096375451183b42b23b18115dc", "20261022"),
    "bridge": ("Matt1up/stillwater-lift-bridge-photogrammetry",
               "3ddd88f32fba71ce626af447685614b3b066f37f", "20261031"),
}
ROLES = {"mill": ("train", 64), "survey": ("score", 16), "bridge": ("validate", 24)}
RELEASE = "20260908"
SAMPLE_SEED = 30200


def sha(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def fetch(root: Path, site: str, filename: str) -> Path:
    repo, rev, _ = SITES[site]
    path = root/site/Path(filename).name
    path.parent.mkdir(exist_ok=True, parents=True)
    if not path.exists():
        part = path.with_suffix(path.suffix+".part")
        url = f"https://huggingface.co/datasets/{repo}/resolve/{rev}/{filename}"
        subprocess.run(["curl", "-fsSL", "--proto", "=https", "--max-time", "90",
                        "--retry", "3", "-o", str(part), url], check=True)
        part.replace(path)
    return path


def records(root: Path, site: str) -> dict:
    frames = {}
    for line in (root/site/"images.txt").read_text().splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        parts = line.split()
        name = parts[-1]
        if len(parts) != 10 or Path(name).name != name or not name.endswith("_D.JPG"):
            raise ValueError("expected a DJI COLMAP camera export with empty point tracks")
        date = datetime.strptime(name.split("_")[1], "%Y%m%d%H%M%S")
        if date.strftime("%Y%m%d") != SITES[site][2] or SITES[site][2] <= RELEASE:
            raise ValueError("wrong flight or pre-release photo")
        q = np.array(parts[1:5], dtype=float)
        if not np.isclose(np.linalg.norm(q), 1., atol=1e-6) or name in frames:
            raise ValueError("invalid or duplicate camera")
        frames[name] = (date, q/np.linalg.norm(q), int(parts[8]))
    return frames


def sample(root: Path, site: str) -> list[dict]:
    """Sample disjoint blocks by ground-truth motion only, before seeing predictions."""
    frames = records(root, site)
    names = sorted(frames)
    low, high = [], []
    for start in range(0, len(names)-3, 4):
        block = names[start:start+4]
        dates, q, _ = zip(*(frames[n] for n in block))
        if any(not 0 < (b-a).total_seconds() <= 5 for a, b in zip(dates, dates[1:])):
            continue
        span = 2*np.degrees(np.arccos(np.clip(np.abs(np.array(q) @ np.array(q).T).min(), 0, 1)))
        row = dict(names=block, span=float(span))
        if span < 3:
            low.append(row)
        elif 5 <= span < 35:
            high.append(row)
    rng = np.random.default_rng(SAMPLE_SEED + list(SITES).index(site))
    role, n = ROLES[site]
    picked = []
    for group, candidates in enumerate((low, high)):
        for j, i in enumerate(rng.choice(len(candidates), size=n//2, replace=False)):
            row = candidates[i]
            if j % 2:
                row["names"].reverse()
            picked.append(dict(role=role, group=group, **row))
    return picked


def check_date(path: Path, site: str) -> str:
    with Image.open(path) as image:
        exif = image.getexif()
        stamp = exif.get_ifd(34665).get(36867)
        if image.size != (4096, 3072) or exif.get(274, 1) != 1:
            raise ValueError("unexpected dimensions or orientation")
    if not stamp or datetime.strptime(stamp, "%Y:%m:%d %H:%M:%S").strftime("%Y%m%d") != SITES[site][2]:
        raise ValueError(f"missing or mismatched capture date for {path.name}")
    return stamp


def acquire(root: Path) -> dict:
    output = {}
    for site, (repo, rev, day) in SITES.items():
        for file in ("images.txt", "cameras.txt"):
            fetch(root, site, f"{site}/poses/colmap/{file}")
        card = fetch(root, site, "README.md")
        if "license: cc-by-4.0" not in card.read_text():
            raise ValueError("unexpected dataset terms")
        blocks = sample(root, site)

        def download(name):
            path = fetch(root, site, f"{site}/images/{name}")
            return dict(sha256=sha(path), captured=check_date(path, site))

        names = [name for row in blocks for name in row["names"]]
        with ThreadPoolExecutor(max_workers=4) as pool:
            files = dict(zip(names, pool.map(download, names), strict=True))
        output[site] = dict(repo=repo, revision=rev, flight=day, blocks=blocks, files=files,
                            calibration={k: sha(root/site/k) for k in ("cameras.txt", "images.txt")})
        print(site, len(files), "timestamps verified", flush=True)
    hashes = [meta["sha256"] for scene in output.values() for meta in scene["files"].values()]
    if len(set(hashes)) != sum(count*4 for role, count in ROLES.values()):
        raise ValueError("duplicate photographs")
    return output


if __name__ == "__main__":
    import sys
    source = Path(sys.argv[1])
    manifest = acquire(source)
    text = json.dumps(manifest, indent=2, allow_nan=False) + "\n"
    path = source/"manifest.json"
    if path.exists() and path.read_text() != text:
        raise ValueError("manifest changed")
    path.write_text(text)
