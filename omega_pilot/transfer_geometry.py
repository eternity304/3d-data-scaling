"""Validate the transfer design against rendered geometry without model outputs."""

import json
import sys
from pathlib import Path

import numpy as np

from .flow import describe, sample
from .scene import CameraPath, render
from .transfer_design import CHECK, QUERY, STRATA, design, fingerprint
from .transfer_metrics import geometry, predict
from .pretrain_data import SIDE


def clip(layout: int, stratum: int, arm: int):
    axis, b, travel = STRATA[stratum]
    path = CameraPath(((1, 0), (0, 1))[axis], turn=.145*travel*arm)
    return render(layout, b*travel, SIDE, path=path, focal_ratio=1.)


def features(views, arm: int) -> list[float]:
    k = np.array([[views.focal, 0, SIDE/2], [0, views.focal, SIDE/2], [0, 0, 1]])
    rgb = np.moveaxis(views.rgb, 1, -1)
    anchor = sample(rgb[0], views.depth[0], k, views.poses[0], stride=4)
    rows = [describe(anchor, rgb[j], views.depth[j], k, views.poses[j]) for j in (1, 2, 3)]
    if any(not r["usable"] or r["rho"] is None or arm*r["rho"] <= 0 for r in rows):
        raise ValueError("ambiguous motion or insufficient visibility")
    fields = ("rho", "parallax_deg", "visibility", "displacement")
    return np.mean([[r[f] for f in fields] for r in rows], axis=0).tolist()


def pair(layout: int, stratum: int, arm: int) -> list:
    a, b = [clip(layout, stratum, sign) for sign in (arm, -arm)]
    np.testing.assert_array_equal(a.rgb[0], b.rgb[0])
    centers = []
    for v in (a, b):
        centers.append(-np.einsum("vji,vj->vi", v.poses[:, :, :3], v.poses[:, :, 3]))
    np.testing.assert_allclose(*centers, atol=1e-7)
    return [features(a, arm), features(b, -arm)]


def build() -> dict:
    plan = design()
    data = dict(design=fingerprint(plan))
    data["train"] = [pair(**row) for row in plan["train"]]
    for key, seeds in (("check", CHECK), ("query", QUERY)):
        data[key] = [f for s in seeds for i in range(len(STRATA)) for f in pair(s, i, -1)]
    validate(data)
    return data


def validate(data: dict) -> np.ndarray:
    plan = design()
    if data["design"] != fingerprint(plan):
        raise ValueError("wrong design")
    train = np.array(data["train"])
    for key, seeds in (("check", CHECK), ("query", QUERY)):
        values = np.asarray(data[key]).reshape(len(seeds), len(STRATA), 2, 4)
        if not np.isfinite(values).all() or not (values[..., 0]*[-1, 1] > 0).all():
            raise ValueError("invalid evaluation geometry")
    signs = np.array([row["arm"] for row in plan["train"]])
    if train.shape != (len(signs), 2, 4) or not (train[:, :, 0]*signs[:, None]*[1, -1] > 0).all():
        raise ValueError("invalid training geometry")
    scores = geometry(train.reshape(-1, 4), np.array(data["query"])).reshape(len(train), 2, -1)
    for kind in ("remove", "replace"):
        if (predict(scores[None], kind)[0].std(axis=0) == 0).any():
            raise ValueError("degenerate baseline")
    return scores


if __name__ == "__main__":
    Path(sys.argv[1]).write_text(json.dumps(build(), allow_nan=False)+"\n")
