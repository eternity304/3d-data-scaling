"""Replay paired transfer effects from labels, block orders and camera predictions."""

import json
import sys
from itertools import product
from pathlib import Path

import numpy as np

from .balance_report import checked, degrees
from .fit_data import MOTIONS
from .fit_report import score
from .fit_response import response
from .pretrain import CHECKS, STEPS
from .texture_data import BANKS, BATCH, POLICIES, SEEDS, TRAIN, schedule, verify

PANELS = ("fresh", "novel")


def panel(data: dict, labels: dict, split: str) -> dict:
    poses = data[split]
    row = score(poses, labels, split)
    row["shuffled"] = score(data[split+"_shuffled"], labels, split)["angle"]
    # Exploratory decomposition with exactly the same predictions and turn magnitudes.
    # Reversing a pure turn transposes the target rotation, cancelling the usual transpose.
    reversed_error = degrees(poses[:, 1:, :, :3].astype(float)
                             @ labels[split+"_rotation"][:, 1:].astype(float))
    row["sign_average"] = (float(reversed_error.mean()) + row["angle"])/2
    row["sign_advantage"] = row["sign_average"] - row["angle"]
    # The renderer stores arm as travel sign times world-turn sign.
    turn = [MOTIONS.index((b, t, -a)) for b, t, a in MOTIONS]
    travel = [MOTIONS.index((b, -t, -a)) for b, t, a in MOTIONS]
    for name, pred, field, partner in (
        ("turn", poses[:, 1:, :, :3], "rotation", turn),
        ("travel", poses[:, 1:, :, 3], "translation", travel),
    ):
        values = response(pred, labels[split+"_"+field][:, 1:], partner)
        # Each response group here is one axis and texture, not a unique scene.
        row[name+"_gain"] = values["mean_gain"]
        row[name+"_ordering"] = values["ordering"]
    return row


def compare(pairs: list[tuple[dict, dict]]) -> dict:
    if len(pairs) != len(SEEDS):
        raise ValueError("expected all paired seeds")
    differences, controls = [], []
    for fixed, diverse in pairs:
        if fixed["pairs"] != diverse["pairs"]:
            raise ValueError("mismatched denominators")
        differences.append(diverse["joint"]-fixed["joint"])
        controls.append(diverse["angle"] < min(diverse["stationary"], diverse["shuffled"])
                        and min(diverse["turn_gain"], diverse["travel_gain"]) > 0)
    return dict(differences=differences, controls=controls,
                mean_pp=float(100*np.mean(differences)/pairs[0][0]["pairs"]),
                passed=all(controls) and min(differences) > 0)


def report(root: Path) -> dict:
    meta = json.loads((root/"training.json").read_text())
    if (meta["checks"], meta["batch"], meta["width"], meta["steps"]) != (list(CHECKS), BATCH, 64, STEPS):
        raise ValueError("wrong training configuration")
    labels = checked(root/"labels.npz", meta["files"]["labels.npz"])
    orders = checked(root/"orders.npz", meta["files"]["orders.npz"])
    for split in BANKS:
        prefix = split+"_"
        verify({k[len(prefix):]: v for k, v in labels.items() if k.startswith(prefix)}, split)
    expected = set(product(SEEDS, POLICIES))
    initial, rows = {}, {}
    for arm in meta["arms"]:
        seed, policy = arm["seed"], arm["policy"]
        if (seed, policy) not in expected:
            raise ValueError("invalid or duplicate arm")
        expected.remove((seed, policy))
        stem = f"{seed}-{policy}"
        order = orders[stem]
        np.testing.assert_array_equal(order, schedule(seed)[policy])
        index = (np.sort(order[:len(TRAIN)])[:, None]*BATCH + np.arange(BATCH)).ravel()
        common = {k: v[index] for k, v in labels.items() if k.startswith("train_")}
        data = checked(root/f"{stem}.npz", arm["predictions"])
        first = data["common"][0]
        np.testing.assert_array_equal(first, initial.setdefault(seed, first))
        row = {s: panel(data, labels, s) for s in PANELS}
        row["common"] = {str(i): score(p, common)
                         for i, p in zip(CHECKS, data["common"], strict=True)}
        rows[stem] = row
    if expected:
        raise ValueError("missing training outcomes")
    effects = {s: compare([(rows[f"{i}-fixed"][s], rows[f"{i}-diverse"][s]) for i in SEEDS])
               for s in PANELS}
    return dict(arms=rows, effects=effects, passed=all(x["passed"] for x in effects.values()))


if __name__ == "__main__":
    print(json.dumps(report(Path(sys.argv[1])), indent=2, allow_nan=False))
