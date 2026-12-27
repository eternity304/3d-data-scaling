"""Disjoint development clips and anchor-preserving support controls."""

import json
from pathlib import Path

import numpy as np
import torch

from .drone_data import sha
from .fit_data import MOTIONS, motion_grid
from .pretrain import FIELDS, batch
from .transfer_design import STRATA

LAYOUTS = tuple(range(880000, 880016))
CONTROLS = ("intact", "repeat", "redundant", "mismatch", "second", "third")
SOURCES = Path(__file__).resolve().parents[1]/"research"
WIDTH = 2*len(STRATA)


def checkpoints(source: Path = SOURCES) -> list[dict]:
    """All final width-64 joint states from the three generalization cohorts."""
    result = []
    for study in ("pretrain-28447", "balance-1656048", "texture-1656703"):
        file = source/(study+".json" if study.startswith("pretrain") else study+"/training.json")
        for arm in json.loads(file.read_text())["arms"]:
            seed = arm["seed"]
            if "size" in arm:
                last = arm["checks"][-1]
                family = "layouts-"+str(arm["size"])
                path, digest = study+"/"+last["path"], last["sha256"]
            else:
                family = arm["policy"]
                stem = f"views-input-v1/{study}/{seed}-{family}"
                if "checks" in arm:
                    path, digest = stem+"-1000.pt", arm["checks"][-1]["state"]
                else:
                    path, digest = stem+".pt", arm["checkpoint"]
            result.append(dict(family=family, seed=seed, path=path, sha256=digest))
    if len({r["sha256"] for r in result}) != 20 or len(result) != 20:
        raise ValueError("unexpected or duplicate checkpoints")
    return result


def load_state(root: Path, entry: dict):
    path = root/entry["path"]
    if sha(path) != entry["sha256"]:
        raise ValueError("state hash mismatch")
    data = torch.load(path, map_location="cpu", weights_only=True)
    policy = data.get("policy", "layouts-"+str(data.get("size")))
    if (data["step"], data["seed"], policy) != (1000, entry["seed"], entry["family"]):
        raise ValueError("wrong checkpoint metadata")
    return data["model"]


def panel(layouts=LAYOUTS):
    if len(set(layouts)) != len(layouts) or len(layouts) < 2:
        raise ValueError("need disjoint scenes for support mismatch")
    rows = [r for seed in layouts for axis in ((1, 0), (0, 1))
            for r in motion_grid(seed, axis, None)]
    if len(rows) != len(layouts)*WIDTH or 2*len(MOTIONS) != WIDTH:
        raise ValueError("unexpected grid")
    data = {k: torch.from_numpy(np.stack([r[k] for r in rows])) for k in ("rgb", *FIELDS)}
    images, truth = batch(data, slice(None))
    for field in (images[:, 0], truth.depth[:, 0], truth.focal):
        grouped = field.unflatten(0, (len(layouts), WIDTH))
        if not torch.equal(grouped, grouped[:, :1].expand_as(grouped)):
            raise ValueError("changing anchor")
    return images, truth


def intervene(images: torch.Tensor, control: str) -> torch.Tensor:
    if control == "intact":
        return images
    if control == "mismatch":
        if len(images) < 2*WIDTH or len(images) % WIDTH:
            raise ValueError("mismatch needs complete paired layouts")
        return torch.cat((images[:, :1], images[:, 1:].roll(-WIDTH, dims=0)), dim=1)
    index = {"repeat": 0, "redundant": 1, "second": 2, "third": 3}[control]
    return images[:, [0, index, index, index]]
