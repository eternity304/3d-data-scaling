"""Read-only diagnostics for the pinned VGGT-Ω 416 reproduction model."""

from contextlib import ExitStack
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .drone_data import sha
from .oracle_geometry import degrees, direction_error
from .patch_capture import cosine

SIDE, PATCH, FRAMES = 416, 16, 4
COUNT = (SIDE//PATCH)**2
BLOCKS = (4, 11, 17, 23)
LAYERS = ("dino",) + tuple(f"{kind}{i}" for i in BLOCKS for kind in ("frame", "cross"))
BINS = ("visible", "one_patch", "one_eighth")
METRICS = ("top1", "top5", "mrr", "pixel_error")
CHECKPOINT = "vggt_omega_1b_416_reproduce.pt"
WEIGHTS_SHA = "e900833330eb0e570e10543e6108d0dd704fa7c8dbc32738a645987875298896"


def load_frozen(path: Path, *, shapes_only: bool):
    from vggt_omega.models import VGGTOmega

    if path.name != CHECKPOINT or sha(path) != WEIGHTS_SHA:
        raise ValueError("wrong reproduction checkpoint")
    if shapes_only:
        with torch.device("meta"):
            model = VGGTOmega(autocast=False).to("meta")
        weights = torch.load(path, mmap=True, weights_only=True, map_location="meta")
        model.load_state_dict(weights, strict=True)
    else:
        # Construct nonpersistent normalization and rotary buffers on CPU.
        model = VGGTOmega()
        weights = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
        model.load_state_dict(weights, strict=True)
        model.cuda()
    return model.eval().requires_grad_(False)


@torch.inference_mode()
def observe(model, rgb: torch.Tensor) -> tuple[dict, torch.Tensor]:
    if model.training or any(p.requires_grad for p in model.parameters()):
        raise ValueError("expected frozen evaluation weights")
    if tuple(rgb.shape) != (FRAMES, 3, SIDE, SIDE):
        raise ValueError("unexpected resolution or frame count")
    captured = {}

    def initial(module, inputs, output):
        x = output["x_norm_patchtokens"] if isinstance(output, dict) else output
        if x.shape != (FRAMES, COUNT, 1024):
            raise ValueError("unexpected patch encoder")
        captured["dino"] = x.unsqueeze(0)

    def blocks(module, inputs, output):
        sequence, first = output
        if first != 17 or tuple(i for i, x in enumerate(sequence) if x is not None) != BLOCKS:
            raise ValueError("unexpected special tokens or layer cache")
        for i in BLOCKS:
            x = sequence[i]
            if x.shape != (1, FRAMES, COUNT+first, 2048):
                raise ValueError("unexpected cached shape")
            frame, cross = x[:, :, first:].chunk(2, -1)
            captured[f"frame{i}"], captured[f"cross{i}"] = frame, cross

    with ExitStack() as stack:
        stack.callback(model.aggregator.patch_embed.register_forward_hook(initial).remove)
        stack.callback(model.aggregator.register_forward_hook(blocks).remove)
        output = model(rgb)
    if tuple(captured) != LAYERS or output["pose_enc"].shape != (1, FRAMES, 9):
        raise ValueError("incomplete outputs")
    return captured, output["pose_enc"]


def relative_poses(extrinsics: np.ndarray) -> np.ndarray:
    """Convert camera-from-world extrinsics to camera-from-anchor."""
    r, t = extrinsics[..., :3], extrinsics[..., 3:]
    relative = r @ r[0].T
    return np.concatenate((relative, t-relative @ t[0]), -1)


def pose_errors(predicted, truth):
    prediction = relative_poses(predicted.astype(float))
    target = relative_poses(truth.astype(float))
    return np.array([[degrees(p[:, :3] @ t[:, :3].T), direction_error(p[:, 3], t[:, 3]),
                      degrees(t[:, :3])] for p, t in zip(prediction[1:], target[1:], strict=True)])


def score_affinity(scores, target, xy, centers):
    """Rank the correct cell. Ties use mean rank, top-k credit and distance over all maxima."""
    valid_target = target.clamp_min(0)
    true = scores.gather(-1, valid_target.unsqueeze(-1))
    higher = (scores > true).sum(-1)
    equal = (scores == true).sum(-1).clamp_min(1)
    best = scores == scores.amax(-1, keepdim=True)
    distance = torch.linalg.vector_norm(centers-xy.unsqueeze(-2), dim=-1)
    return torch.stack([((k-higher)/equal).clamp(0, 1) for k in (1, 5)] +
                       [1/(higher+(equal+1)*.5), (distance*best).sum(-1)/best.sum(-1)], dim=-1)


@torch.inference_mode()
def measure(tokens, labels, xy):
    device = next(iter(tokens.values())).device
    labels = torch.as_tensor(labels, device=device)
    xy = torch.as_tensor(xy, device=device, dtype=torch.float32)
    target, coverage, distance = labels.unbind(-1)
    valid = target >= 0
    clean = valid & (coverage >= PATCH**2/2)
    masks = torch.stack([valid, clean & (distance >= PATCH), clean & (distance >= SIDE/8)])
    centers = torch.arange(PATCH//2, SIDE, PATCH, device=device)+.5-SIDE/2
    y, x = torch.meshgrid(centers, centers, indexing="ij")
    centers = torch.stack([x, y], dim=-1).reshape(COUNT, 2)
    totals = []
    for feature in tokens.values():
        sim = cosine(feature.float())[0]
        stats = score_affinity(sim, target.long(), xy, centers)
        totals.append(torch.einsum("bsp,spm->bm", masks.float(), stats))
    totals = torch.stack(totals).cpu().numpy()
    if not np.isfinite(totals).all() or any(not torch.isfinite(x).all() for x in tokens.values()):
        raise ValueError("invalid retrieval results")
    return totals, masks.sum((1, 2)).cpu().numpy()
