"""Evaluate visible patch retrieval and motion contrasts without fitting a probe."""

import argparse
import json
from pathlib import Path
from time import monotonic

import numpy as np
import torch

from .drone_data import sha
from .patch_capture import capture, cosine, retrieval
from .patch_geometry import COUNT, labels, patch_votes, shuffle_surfaces
from .pretrain_data import PATCH
from .pretrain_model import SmallGeometry
from .stage1_panel import GRID, SEEDS, STEPS, panel
from .stage1_run import ARCHIVE

ROOT = ARCHIVE.parent/"stage1-28470"
SCENE = int(np.prod(GRID))


def masks(geometry):
    dest, coverage, distance = np.moveaxis(geometry, -1, 0)
    visible = dest >= 0
    clean = visible & (coverage >= PATCH**2/2)
    return dict(visible=visible, split=visible & ~clean, near=clean & (distance < 4),
                middle=clean & (distance >= 4) & (distance < 8),
                far=clean & (distance >= 8))


def measure(images, data, geometry, model=None, replay=None, *, detail=False):
    """Process a layout at a time. Store sufficient statistics for paired replay."""
    hits, motion, features = {}, {}, {}
    for i in range(len(data.manifest)):
        sl = slice(i*SCENE, (i+1)*SCENE)
        values = images[sl]
        rgb = torch.from_numpy(values).float()/255
        if model is None:
            patches = torch.nn.functional.unfold(rgb.flatten(0, 1)*2-1, PATCH, stride=PATCH)
            scores = dict(rgb=cosine(patches.transpose(1, 2).reshape(SCENE, 4, COUNT, -1)).numpy(),
                          votes=np.stack([patch_votes(x) for x in values]))
            cameras = {}
        else:
            scores, cameras, rotation = capture(model, rgb, detail=detail)
            if replay is not None:
                error = rotation[:, 1:] @ data.truth.rotation[sl, 1:].transpose(-1, -2)
                sine = (error-error.transpose(-1, -2)).norm(dim=(-2, -1))/(8**.5)
                cosine_angle = (error.diagonal(dim1=-2, dim2=-1).sum(-1)-1)/2
                angle = torch.rad2deg(torch.atan2(sine, cosine_angle)).mean(1)
                np.testing.assert_allclose(angle.numpy(), replay[sl], atol=1e-4)
        steps = data.steps[sl]/(STEPS @ STEPS)
        target = geometry[sl, ..., 0].astype(int)
        groups = masks(geometry[sl])
        for name, score in scores.items():
            credit, flow = retrieval(score, target)
            hits.setdefault(name, []).append([credit[g].sum() for g in groups.values()])
            projection = flow[np.arange(SCENE), :, data.axis[sl]]
            motion.setdefault(name, []).append((projection*steps).sum(1))
        if detail:
            continue
        for name, x in cameras.items():
            relative = x[:, 1:]-x[:, :1]
            features.setdefault(name, []).append(np.einsum("bvd,bv->bd", relative, steps))
    return hits, motion, features


def states(archive):
    for arm in archive["arms"]:
        for check in arm["checks"]:
            if check["step"] == 1000 or (arm["size"] == 2000 and check["step"] == 0):
                yield arm, check


@torch.inference_mode()
def run(source: Path, dest: Path, *, detail=False):
    start = monotonic()
    torch.set_num_threads(1)
    archive = json.loads(ARCHIVE.read_text())
    if sha(source/"results.json") != sha(ARCHIVE):
        raise ValueError("wrong pilot archive")
    design = json.loads((ROOT/"design.json").read_text())
    if design["measurements"] != sha(ROOT/"measurements.npz"):
        raise ValueError("changed stage 1 inputs")
    geometries = []

    def collect(views, order):
        geometries.append(labels(views, order))

    data = panel(on_geometry=collect)
    geometry = np.repeat(np.stack(geometries), 2, axis=0)
    groups = masks(geometry)
    if data.manifest != design["scenes"] or not all(g.reshape(len(SEEDS), -1).any(1).all()
                                                    for g in groups.values()):
        raise ValueError("unexpected panel or empty scene stratum")
    with np.load(ROOT/"measurements.npz") as prior:
        np.testing.assert_array_equal(data.visibility, prior["visibility"])
        angles = {r["file"]: row for r, row in zip(design["runs"], prior["angle"], strict=True)
                  if r["mixed"]}
    counts = np.stack([x.reshape(len(SEEDS), -1).sum(1) for x in groups.values()], -1)
    identity = geometry[..., 0] == np.arange(COUNT)
    same = np.stack([(identity & x).reshape(len(SEEDS), -1).sum(1) for x in groups.values()], -1)
    result = dict(counts=counts, same=same, axes=data.axis[::SCENE])
    draws = [] if detail else [("control", None, None)]
    for arm, check in states(archive):
        if detail and arm["size"] != 2000:
            continue
        tag = f'{arm["seed"]}_{arm["size"] if check["step"] else 0}'
        draws.append((tag, check["path"], check["sha256"]))
    model = SmallGeometry().eval().requires_grad_(False)
    intact = data.rgb.numpy()
    shuffled = shuffle_surfaces(intact)
    for tag, filename, checksum in draws:
        if filename:
            path = source/filename
            if sha(path) != checksum:
                raise ValueError("checkpoint mismatch")
            state = torch.load(path, weights_only=True, map_location="cpu")
            model.load_state_dict(state["model"], strict=True)
        for mode, clips in (("same", intact), ("swap", shuffled)):
            hits, motion, features = measure(clips, data, geometry, model if filename else None,
                                             angles[filename] if filename and mode == "same" else None,
                                             detail=detail)
            for name in hits:
                prefix = f"{tag}/{mode}/{name}"
                result[prefix+"/hits"] = np.array(hits[name])
                if not detail:
                    result[prefix+"/motion"] = np.array(motion[name], dtype=np.float32)
            for name, feature in features.items():
                # Store each layout's mean signed token difference for the other-layout test.
                x = np.array(feature).reshape(len(SEEDS), *GRID, -1)
                contrasts = [np.diff(x, axis=a).mean((1, 2, 3, 4, 5)) for a in (3, 4)]
                result[f"{tag}/{mode}/{name}/contrast"] = np.stack(contrasts).astype(np.float32)
            print(tag, mode, round(monotonic()-start, 1), flush=True)
    file = dest/"retrieval.npz"
    np.savez_compressed(file, **result)
    meta = dict(detail=detail, seeds=SEEDS, groups=list(groups), states=draws, source=source.name,
                panel=design["measurements"], archive=sha(ARCHIVE), sha256=sha(file),
                torch=torch.__version__, numpy=np.__version__, elapsed=monotonic()-start)
    (dest/"design.json").write_text(json.dumps(meta, indent=2)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--detail", action="store_true", help="center patch features and retain heads separately")
    run(**vars(parser.parse_args()))
