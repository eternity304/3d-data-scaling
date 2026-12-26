"""Reconstruct a paired policy comparison from the Trillium scratch run."""

import json
import sys
from pathlib import Path

import numpy as np

from .balance_data import EVAL, GRID, POLICIES, SEEDS, TRAIN, schedules
from .drone_data import sha
from .pretrain import BATCH, CHECKS, STEPS
from .stage1_report import resample, summarize

KEYS = ("joint", "direction", "rotation", "angle", "predicted_turn", "stationary", "point",
        "undefined", "opposing_joint", "reinforcing_joint", "opposing_direction",
        "reinforcing_direction", "opposing_rotation", "reinforcing_rotation")


def degrees(r):
    sine = np.linalg.norm(r-r.swapaxes(-1, -2), axis=(-2, -1))/np.sqrt(8)
    cosine = (np.trace(r, axis1=-2, axis2=-1)-1)/2
    return np.rad2deg(np.arctan2(sine, cosine))


def metrics(rotation, translation, target_r, target_t):
    """Compute support-only errors. The zero translation vector always fails."""
    angle = degrees(rotation @ target_r.swapaxes(-1, -2))
    valid = np.linalg.norm(translation, axis=-1) > 1e-10
    if np.any(np.linalg.norm(target_t, axis=-1) <= 1e-10):
        raise ValueError("expected a nonzero baseline")
    direction = np.rad2deg(np.arctan2(np.linalg.norm(np.cross(translation, target_t), axis=-1),
                                     (translation*target_t).sum(-1)))
    if not all(np.isfinite(x).all() for x in (rotation, translation, angle, direction)):
        raise ValueError("nonfinite predictions")
    rot = angle <= 2
    travel = valid & (direction <= 15)
    return dict(joint=rot & travel, direction=travel, rotation=rot, angle=angle,
                predicted_turn=degrees(rotation), stationary=degrees(target_r), undefined=~valid)


def per_layout(data, labels, prefix=""):
    def column(z, name):
        return z[name][:, 1:].astype(float)

    values = metrics(column(data, prefix+"rotation"), column(data, prefix+"translation"),
                     column(labels, "rotation"), column(labels, "translation"))
    values["point"] = data[prefix+"point"]
    for arm, name in ((-1, "opposing"), (1, "reinforcing")):
        for k in ("joint", "direction", "rotation"):
            values[name+"_"+k] = values[k][labels["arm"] == arm]
    return np.stack([values[k].reshape(len(EVAL), -1).mean(1) for k in KEYS], -1)


def checked(path, digest):
    if sha(path) != digest:
        raise ValueError(f"changed file {path.name}")
    with np.load(path) as z:
        return dict(z)


def extract(root: Path):
    meta = json.loads((root/"training.json").read_text())
    if (meta["steps"], meta["batch"], sha(root/"data"/"seal.json")) != (STEPS, BATCH, meta["data"]):
        raise ValueError("wrong budget or data")
    orders = checked(root/"orders.npz", meta["orders"])
    labels = checked(root/"labels.npz", meta["labels"])
    np.testing.assert_array_equal(labels["seed"], np.repeat(EVAL, 2*len(GRID)))
    np.testing.assert_array_equal(labels["arm"], np.tile([-1, 1], len(GRID)*len(EVAL)))
    np.testing.assert_array_equal(np.sign(labels["turn"])*labels["travel"], labels["arm"])
    expected = {(seed, p) for seed in SEEDS for p in POLICIES}
    values, rates = {}, []
    for seed in SEEDS:
        plan = schedules(seed, len(TRAIN), BATCH, STEPS)
        for name, order in plan.items():
            np.testing.assert_array_equal(orders[f"{seed}-{name}"], order)
        rates.append(float((plan["random"] != plan["balanced"]).mean()))
    for arm in meta["arms"]:
        key = arm["seed"], arm["policy"]
        if key not in expected or [c["step"] for c in arm["checks"]] != list(CHECKS):
            raise ValueError("duplicate or incomplete arm")
        expected.remove(key)
        rows = []
        for check in arm["checks"]:
            stem = f"{key[0]}-{key[1]}-{check['step']}"
            data = checked(root/f"{stem}.npz", check["predictions"])
            rows.append(per_layout(data, labels))
        rows.append(per_layout(data, labels, "shuffled_"))
        values[key] = np.stack(rows)
    if expected:
        raise ValueError("missing training arms")
    panel = np.stack([[values[s, p] for p in POLICIES] for s in SEEDS])
    return panel, np.array(rates)


def report(panel, rates):
    shape = (len(SEEDS), len(POLICIES), len(CHECKS)+1, len(EVAL), len(KEYS))
    if panel.shape != shape or not np.isfinite(panel).all():
        raise ValueError("invalid measurement panel")
    np.testing.assert_allclose(panel[:, 0, 0], panel[:, 1, 0], atol=1e-7, rtol=0)
    intact = panel[:, :, -2]
    delta = intact[:, 1]-intact[:, 0]
    draws = resample(np.asarray(EVAL) % 2)
    paired = {k: summarize(delta[..., i].mean(0), draws) for i, k in enumerate(KEYS)}

    def row(x):
        return dict(zip(KEYS, x.mean(0).tolist(), strict=True))

    arms = []
    for i, seed in enumerate(SEEDS):
        for j, policy in enumerate(POLICIES):
            rows = [row(x) for x in panel[i, j]]
            final, shuffled = rows[-2:]
            arms.append(dict(seed=seed, policy=policy, final=final, shuffled=shuffled,
                             history=rows[:-1], camera_pass=final["angle"] < min(
                                 final["stationary"], shuffled["angle"])))
    camera = all(a["camera_pass"] for a in arms)
    per_seed = [dict(seed=s, **row(x)) for s, x in zip(SEEDS, delta, strict=True)]
    promote = (camera and all(v["joint"] > 0 for v in per_seed)
               and all(paired[k]["mean"] >= 0 for k in ("direction", "rotation")))
    averages = {p: row(intact[:, j].mean(0)) for j, p in enumerate(POLICIES)}
    return dict(checks=CHECKS, seeds=SEEDS, layouts=len(EVAL), slots_changed=rates.tolist(),
                averages=averages, per_seed=per_seed, paired=paired, camera_pass=camera,
                promote=promote, arms=arms)


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    if len(sys.argv) == 3:
        data, changed = extract(folder)
        np.savez_compressed(Path(sys.argv[2]), panel=data, rates=changed)
    else:
        with np.load(folder/"layouts.npz") as f:
            data, changed = f["panel"], f["rates"]
    print(json.dumps(report(data, changed), indent=2, allow_nan=False))
