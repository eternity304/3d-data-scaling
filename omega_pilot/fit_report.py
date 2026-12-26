"""Validate archived camera predictions and replay the paired memorization screen."""

import json
import sys
from itertools import product
from pathlib import Path

import numpy as np

from .balance_report import checked, metrics
from .fit_data import MOTIONS, NOVEL, OBJECTIVES, SEEDS, TRAIN, WIDTHS
from .pretrain import CHECKS, STEPS


def score(poses: np.ndarray, labels: dict, split: str = "train") -> dict:
    target = labels[split+"_rotation"][:, 1:].astype(float)
    translation = labels[split+"_translation"][:, 1:].astype(float)
    arm = labels[split+"_arm"]
    if poses.shape != (len(target), 4, 3, 4):
        raise ValueError("unexpected camera shape")
    p = poses[:, 1:].astype(float)
    m = metrics(p[..., :3], p[..., 3], target, translation)
    result = {k: int(m[k].sum()) for k in ("joint", "rotation", "direction", "undefined")}
    result.update(pairs=m["joint"].size,
                  translation_rmse=float(np.sqrt(np.mean((p[..., 3]-translation)**2))))
    for k in ("angle", "predicted_turn", "stationary"):
        result[k] = float(m[k].mean())
    for sign, key in ((-1, "opposing"), (1, "reinforcing")):
        result[key] = int(m["joint"][arm == sign].sum())
    return result


def passed(final: dict, shuffled: dict) -> bool:
    return (final["joint"] >= .95*final["pairs"]
            and final["angle"] < min(final["stationary"], shuffled["angle"]))


def report(root: Path) -> dict:
    meta = json.loads((root/"training.json").read_text())
    batch = len(TRAIN)*len(MOTIONS)
    if (meta["steps"], meta["batch"], meta["checks"]) != (STEPS, batch, list(CHECKS)):
        raise ValueError("wrong schedule")
    labels = checked(root/"labels.npz", meta["files"]["labels.npz"])
    for key, seeds in (("train", TRAIN), ("texture", TRAIN), ("novel", NOVEL)):
        np.testing.assert_array_equal(labels[key+"_seed"], np.repeat(seeds, len(MOTIONS)))
        for field, column in zip(("baseline", "travel", "arm"), zip(*MOTIONS), strict=True):
            np.testing.assert_array_equal(labels[key+"_"+field], np.tile(column, len(seeds)))
    for field in ("rotation", "translation", "depth", "focal"):
        np.testing.assert_array_equal(labels["train_"+field], labels["texture_"+field])
    initial, rows = {}, {}
    expected = set(product(SEEDS, WIDTHS, OBJECTIVES))
    for arm in meta["arms"]:
        seed, width, objective = (arm[k] for k in ("seed", "width", "objective"))
        key = (seed, width, objective)
        if key not in expected:
            raise ValueError("unexpected or repeated arm")
        expected.remove(key)
        data = checked(root/f"{seed}-{width}-{objective}.npz", arm["predictions"])
        states = data["train"]
        np.testing.assert_array_equal(initial.setdefault(key[:2], states[0]), states[0])
        row = {str(step): score(p, labels) for step, p in zip(CHECKS, states, strict=True)}
        for control in ("texture", "novel", "shuffled", "isolated"):
            row[control] = score(data[control], labels, control if control in ("texture", "novel")
                                 else "train")
        row["passed"] = passed(row[str(STEPS)], row["shuffled"])
        rows[key] = row
    if expected:
        raise ValueError("missing arms")
    result = {}
    for width, objective in product(WIDTHS, OBJECTIVES):
        paired = {str(seed): rows[seed, width, objective] for seed in SEEDS}
        result[f"{width}-{objective}"] = dict(passed=all(v["passed"] for v in paired.values()),
                                             seeds=paired)
    return result


if __name__ == "__main__":
    print(json.dumps(report(Path(sys.argv[1])), indent=2, allow_nan=False))
