"""Replay the registered comparison directly from compact anchor predictions."""

import json
import sys
from pathlib import Path

import numpy as np

from .drone_data import sha
from .omega_diagnostic import SIDE, WEIGHTS_SHA
from .reference_frozen import INPUTS
from .reference_points import losses, rays
from .support_panel import CONTROLS, LAYOUTS, SOURCES, WIDTH, checkpoints
from .support_report import FAMILIES, summarize

METRICS = ("point", "true_focal", "log_focal", "scale")


def read(root: Path, name: str, expected: dict, count: int, *, layouts=LAYOUTS):
    path = root/(name+".npz")
    meta = json.loads((root/(name+".json")).read_text())
    if (meta["sha256"] != sha(path) or meta["layouts"] != list(layouts) or
            meta["controls"] != list(CONTROLS) or meta["width"] != WIDTH or
            any(meta[k] != value for k, value in expected.items())):
        raise ValueError("invalid archive for "+name)
    with np.load(path, allow_pickle=False) as data:
        pred, truth = data["predictions"], data["truth"]
    n = len(layouts)*WIDTH
    if (pred.shape != (count, len(CONTROLS), n, len(rays())+2) or
            truth.shape != (n, len(rays()))):
        raise ValueError("wrong dimensions")
    for x in (truth, pred[:, 1]):
        grouped = x.reshape(*x.shape[:-2], len(layouts), WIDTH, x.shape[-1])
        if not (grouped == grouped[..., :1, :]).all():
            raise ValueError("changing anchor")
    return pred, truth


def compare(pred, truth, seeds, draws):
    values = losses(pred, truth)
    data = np.stack([values[k] for k in METRICS], axis=-1)
    data = data.reshape(len(seeds), len(CONTROLS), draws.shape[1], WIDTH, len(METRICS))
    result = summarize(data, seeds, draws, METRICS)
    sensitivity = summarize(data[..., 1:2], seeds, draws, ("point",))
    result["true_focal_paired"] = sensitivity["paired"]
    result["true_focal_passed"] = sensitivity["passed"]
    return result


def report(root: Path, source: Path = SOURCES) -> dict:
    panel = root/"panel.json"
    info = json.loads(panel.read_text())
    if (info["checkpoint"] != WEIGHTS_SHA or info["side"] != SIDE or
            info["controls"] != list(CONTROLS) or info["layouts"] != list(LAYOUTS)):
        raise ValueError("invalid release input manifest")
    ref, target = read(root, "frozen", dict(inputs=list(INPUTS), checkpoint=WEIGHTS_SHA,
                                           panel=sha(panel)), len(INPUTS))
    states = checkpoints(source)
    proxy, truth = read(root, "proxy", dict(states=states), len(states))
    if not np.array_equal(target, truth):
        raise ValueError("mismatched targets")
    draws = np.random.default_rng(880501).integers(len(LAYOUTS), size=(5000, len(LAYOUTS)))
    groups = {name: compare(ref[i:i+1], truth, ["release"], draws)
              for i, name in enumerate(INPUTS)}
    for family in FAMILIES:
        idx = sorted((i for i, s in enumerate(states) if s["family"] == family),
                     key=lambda i: states[i]["seed"])
        groups[family] = compare(proxy[idx], truth, [states[i]["seed"] for i in idx], draws)
    # Exploratory absolute-error check, deliberately separate from the locked rule.
    flat = np.ones_like(ref[0, 0])
    plane = losses(flat, target)["point"].reshape(len(LAYOUTS), WIDTH).mean(1)
    intact = losses(ref[:, 0], target)
    wins = {}
    for key in ("point", "true_focal"):
        error = intact[key].reshape(len(INPUTS), len(LAYOUTS), WIDTH).mean(2)
        wins[key] = dict(zip(INPUTS, (error < plane).sum(1).tolist(), strict=True))
    return dict(primary_pass=groups["native"]["passed"], groups=groups,
                exploratory_plane=dict(error=float(plane.mean()), layouts_release_better=wins))


if __name__ == "__main__":
    print(json.dumps(report(Path(sys.argv[1])), allow_nan=False, indent=2))
