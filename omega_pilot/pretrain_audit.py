"""Read-only CPU inference to localize point error, with no optimizer or updates."""

import json
import sys
from dataclasses import replace
from pathlib import Path

import torch

from .drone_data import sha
from .pretrain import batch, read
from .pretrain_model import Geometry, SmallGeometry, metrics


def substitute(pred: Geometry, truth: Geometry) -> dict[str, Geometry]:
    return {
        "intact": pred,
        "stationary": replace(pred, translation=torch.zeros_like(pred.translation),
                              rotation=torch.eye(3).expand_as(pred.rotation)),
        "true_motion": replace(pred, rotation=truth.rotation, translation=truth.translation),
        "true_depth": replace(pred, depth=truth.depth),
        "depth_only": replace(truth, depth=pred.depth),
        "motion_only": replace(truth, rotation=pred.rotation, translation=pred.translation),
    }


@torch.inference_mode()
def audit(data: Path, run: Path, dest: Path):
    torch.set_num_threads(1)
    archive = Path(__file__).resolve().parents[1]/"research/pretrain-28447.json"
    results = json.loads(archive.read_text())
    if sha(data/"seal.json") != results["seal"] or sha(run/"results.json") != sha(archive):
        raise ValueError("changed input")
    images, target = batch(read(data, "score", "cpu"), slice(None))
    model = SmallGeometry().eval().requires_grad_(False)
    rows = []
    for arm in results["arms"]:
        check = arm["checks"][-1]
        file = run/check["path"]
        if sha(file) != check["sha256"]:
            raise ValueError("checkpoint changed")
        state = torch.load(file, map_location="cpu", weights_only=True)
        model.load_state_dict(state["model"])
        pred = model(images)
        variants = substitute(pred, target)
        # Destroy cross-view correspondence while keeping each own image.
        single = model(images.flatten(0, 1)[:, None].expand(-1, 4, -1, -1, -1))
        depth = single.depth[:, 0].reshape_as(pred.depth)
        variants["repeated_depth"] = replace(target, depth=depth)
        measures = {key: metrics(value, target)["point"] for key, value in variants.items()}
        error = float(measures["intact"].mean())-check["score"]["point"]
        if abs(error) > 1e-4:
            raise ValueError("CPU replay exceeds tolerance")
        motion = metrics(pred, variants["stationary"])["angle"]
        rows.append(dict(seed=arm["seed"], size=arm["size"], replay_difference=error,
                         predicted_degrees=float(motion.mean()),
                         mean={k: float(v.mean()) for k, v in measures.items()},
                         point={k: v.tolist() for k, v in measures.items()}))
        print(rows[-1]["seed"], rows[-1]["size"], rows[-1]["mean"])
    (dest/"audit.json").write_text(json.dumps(rows, allow_nan=False)+"\n")


if __name__ == "__main__":
    audit(*map(Path, sys.argv[1:]))
