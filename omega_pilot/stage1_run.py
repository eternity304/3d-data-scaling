"""Frozen CPU inference on the motion and appearance panel. No optimizer state is used."""

import json
import sys
from pathlib import Path
from time import monotonic

import numpy as np
import torch

from .drone_data import sha
from .pretrain_model import SmallGeometry, metrics
from .stage1_panel import FACTORS, GRID, LEVELS, SEEDS, STEPS, Panel, panel, path_coefficients

ARCHIVE = Path(__file__).resolve().parents[1]/"research/pretrain-28447.json"


def feature_contrasts(tokens: np.ndarray) -> dict:
    """Retain paired feature changes per scene, collapsing only nuisance factors."""
    x = tokens.reshape(-1, *GRID, tokens.shape[-1]).astype(np.float64)
    result = {}
    for name, axis in (("travel", 3), ("turn", 4), ("texture", 5)):
        changes = np.diff(x, axis=axis).reshape(len(x), -1, x.shape[-1])
        result[name+"_rms"] = np.sqrt(np.mean(changes**2, axis=(1, 2)))
        if name != "texture":
            result[name+"_contrast"] = changes.mean(axis=1)
    return result


@torch.inference_mode()
def evaluate(model: SmallGeometry, data: Panel, mix_views: bool, batch=32) -> dict:
    captured, output, tokens = [], [], []
    hook = model.norm.register_forward_hook(lambda _, args, result: captured.append(result[:, 0]))
    try:
        for start in range(0, len(data.rgb), batch):
            sl = slice(start, start+batch)
            rgb, target = data.batch(sl)
            pred = model(rgb, mix_views=mix_views)
            paths = path_coefficients(pred, data.axis[sl], data.steps[sl])
            cam = captured.pop().reshape(len(rgb), 4, -1).numpy()
            relative = cam[:, 1:]-cam[:, :1]
            tokens.append(np.einsum("bvd,bv->bd", relative, data.steps[sl])/(STEPS @ STEPS))
            values = metrics(pred, target)
            depth = pred.depth.numpy()
            output.append(dict(travel=paths[:, 0], turn=paths[:, 1], depth=depth,
                               translation_rmse=values["translation_rmse"].numpy(),
                               angle=values["angle"].numpy(), point=values["point"].numpy(),
                               log_depth=values["log_depth"].numpy()))
    finally:
        hook.remove()
    arrays = {k: np.concatenate([row[k] for row in output]) for k in output[0]}
    depth = arrays.pop("depth").reshape(len(data.manifest), *GRID, 4, -1)
    # Pair the two surface draws while holding every patch's true depth fixed.
    arrays["texture_depth"] = np.abs(np.diff(np.log(depth), axis=5)).mean(axis=(-1, -2, -3))
    anchor = depth[..., 0, :]
    arrays["anchor_variation"] = np.log(anchor).std(axis=(1, 2, 3, 4)).mean(axis=(1, 2))
    arrays.update(feature_contrasts(np.concatenate(tokens)))
    if not all(np.isfinite(x).all() for x in arrays.values()):
        raise ValueError("nonfinite measurements")
    if not mix_views and arrays["anchor_variation"].max() > 1.e-5:
        raise ValueError("isolated anchor changed with other views")
    return arrays


def run(source: Path, dest: Path) -> None:
    start = monotonic()
    torch.set_num_threads(1)
    archive = json.loads(ARCHIVE.read_text())
    if sha(source/"results.json") != sha(ARCHIVE):
        raise ValueError("unexpected checkpoint manifest")
    data = panel()
    target = path_coefficients(data.truth, data.axis, data.steps)
    design = dict(factors=FACTORS, levels=LEVELS, scenes=data.manifest, steps=STEPS.tolist(),
                  checkpoint_archive=sha(ARCHIVE), source=source.name, runs=[])
    model = SmallGeometry().eval().requires_grad_(False)
    results = []
    for arm in archive["arms"]:
        for check in arm["checks"]:
            path = source/check["path"]
            if sha(path) != check["sha256"]:
                raise ValueError("checkpoint hash mismatch")
            state = torch.load(path, map_location="cpu", weights_only=True)
            if (state["seed"], state["size"], state["step"]) != (
                    arm["seed"], arm["size"], check["step"]):
                raise ValueError("wrong model metadata")
            model.load_state_dict(state["model"], strict=True)
            for mix in ([True, False] if check["step"] == 1000 else [True]):
                values = evaluate(model, data, mix)
                results.append(values)
                design["runs"].append(dict(seed=arm["seed"], size=arm["size"],
                                           step=check["step"], mixed=mix, file=path.name))
                print(path.name, mix, round(monotonic()-start, 1), flush=True)
    out = dest/"measurements.npz"
    np.savez_compressed(out, truth=target, visibility=data.visibility, axis=data.axis,
                        **{k: np.stack([r[k] for r in results]).astype(np.float32)
                           for k in results[0]})
    design.update(measurements=sha(out), scenes_count=len(SEEDS), elapsed=monotonic()-start,
                  torch=torch.__version__, numpy=np.__version__)
    (dest/"design.json").write_text(json.dumps(design, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
