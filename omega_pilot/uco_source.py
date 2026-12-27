"""Fetch four release-listed uCO3D scenes without mirroring multi-GB shards."""

import json
import os
import re
import sys
import tarfile
from pathlib import Path

from .drone_data import sha

REV = "56f6662a6aada86f8da7a6087330ba46e7e48dd3"
SOURCE = "facebook/uco3d"
UPSTREAM = "48b23c8ce72c9a8fcf987f0d7f43d8e4870759f6"
SHARDS = ("00", "01-00", "02-00", "03-00", "04", "05")
LIMIT = 250_000_000


def scene_key(member: str) -> str:
    match = re.fullmatch(r"(\d+-\d+-\d+)-([0-9a-f]{32})\.tar", member)
    if not match:
        raise ValueError("unexpected scene member")
    return "_rgb_video_".join(match.groups())


def fetch_range(shard: str, start: int, size: int, path: Path) -> None:
    import httpx2 as httpx
    from huggingface_hub import hf_hub_url
    from huggingface_hub.utils import build_hf_headers

    if shard not in SHARDS or not 0 < size <= LIMIT or start < 0:
        raise ValueError("outside bounded audit")
    end = start + size - 1
    url = hf_hub_url(SOURCE, f"vggt_omega_anno/{shard}.tar", repo_type="dataset", revision=REV)
    headers = dict(build_hf_headers(), Range=f"bytes={start}-{end}")
    tmp = path.with_suffix(".partial")
    try:
        with httpx.stream("GET", url, headers=headers, follow_redirects=True, timeout=90) as r:
            if r.status_code != 206 or not r.headers.get("content-range", "").startswith(
                    f"bytes {start}-{end}/"):
                raise ValueError(f"range unavailable, HTTP {r.status_code}")
            with tmp.open("wb") as f:
                for chunk in r.iter_bytes():
                    if f.tell()+len(chunk) > size:
                        raise ValueError("oversized response")
                    f.write(chunk)
    except httpx.HTTPError as exc:
        raise RuntimeError(type(exc).__name__) from None
    if tmp.stat().st_size != size:
        raise ValueError("truncated download")
    tmp.replace(path)


def inventory(root: Path, valid: set[str]) -> list[dict]:
    rows = []
    for shard in SHARDS:
        offset = 0
        for _ in range(2):
            header = root/f"{shard}-{offset}.head"
            if not header.exists():
                fetch_range(shard, offset, 512, header)
            member = tarfile.TarInfo.frombuf(header.read_bytes()[:512], "utf-8", "strict")
            key = scene_key(member.name)
            if not member.isfile() or member.size <= 0 or not key.split("_")[-1].startswith(shard[:2]):
                raise ValueError("unexpected outer tar format")
            rows.append(dict(key=key, shard=shard, start=offset+512, size=member.size,
                             member=member.name, listed=key in valid))
            offset += 512 + ((member.size+511)//512)*512
    return rows


def selected(rows: list[dict]) -> list[dict]:
    eligible = [r for r in rows if r["listed"] and r["size"] <= LIMIT]
    result = sorted(eligible, key=lambda r: (r["size"], r["key"]))[:4]
    if len({r["key"] for r in result}) != 4:
        raise ValueError("need four distinct scenes")
    return result


def main(upstream: Path, root: Path):
    if not root.resolve().is_relative_to(Path(os.environ["SCRATCH"]).resolve()):
        raise ValueError("use scratch storage")
    seq = upstream/"training/valid_seqs/uco3d.txt"
    rows = inventory(root, set(seq.read_text().splitlines()))
    hashes = {}
    for row in selected(rows):
        dest = root/row["member"]
        if not dest.exists():
            fetch_range(row["shard"], row["start"], row["size"], dest)
        if dest.stat().st_size != row["size"]:
            raise ValueError("wrong scene size")
        hashes[row["key"]] = sha(dest)
        print(dest.name, row["size"], flush=True)
    record = dict(source=SOURCE, revision=REV, upstream=UPSTREAM, list_sha256=sha(seq),
                  candidates=rows, sha256=hashes)
    (root/"inventory.json").write_text(json.dumps(record, indent=2)+"\n")


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
