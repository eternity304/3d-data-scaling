"""VGGT-Ω final-layer replay and supervised measurements."""

from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from vggt_omega.models import VGGTOmega
from vggt_omega.utils.rotation import quat_to_mat

from .scene import SceneViews


@dataclass(frozen=True)
class Cached:
    camera: Tensor
    dense: Tensor
    rotations: Tensor
    depth: Tensor


class Projections(nn.Module):
    """Reuse only the layers immediately preceding rotation and log-depth."""

    def __init__(self, model: VGGTOmega):
        super().__init__()
        self.camera = model.camera_head.camera_branch[-1]
        self.dense = model.dense_head.proj

    def forward(self, data: Cached) -> tuple[Tensor, Tensor]:
        quat = self.camera(data.camera)[0, :, 3:7]
        log_z = F.pixel_shuffle(self.dense(data.dense), 4)[:, 0]
        return quat_to_mat(quat), log_z


def load(path: Path) -> tuple[VGGTOmega, Projections]:
    model = VGGTOmega().eval()
    state = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    model.requires_grad_(False).cuda()
    heads = Projections(model).requires_grad_(True)
    return model, heads


@torch.no_grad()
def cache(model: VGGTOmega, heads: Projections, scene: SceneViews) -> Cached:
    features = {}

    def capture(layer, inputs):
        features[layer] = inputs[0].detach().clone()

    hooks = [layer.register_forward_pre_hook(capture) for layer in (heads.camera, heads.dense)]
    try:
        out = model(torch.from_numpy(scene.rgb).cuda())
    finally:
        for hook in hooks:
            hook.remove()
    data = Cached(
        features[heads.camera], features[heads.dense],
        torch.as_tensor(scene.poses[:, :, :3], device="cuda", dtype=torch.float32),
        torch.as_tensor(scene.depth, device="cuda"),
    )
    rotation, log_z = heads(data)
    torch.testing.assert_close(rotation, quat_to_mat(out["pose_enc"][0, :, 3:7]))
    torch.testing.assert_close(log_z.exp(), out["depth"][0, ..., 0])
    return data


def rotation_metrics(rotation: Tensor, data: Cached) -> tuple[Tensor, Tensor]:
    """Per-tuple rotation loss and angle, including sequences without depth."""
    relative = rotation[1:] @ rotation[0].T
    target = data.rotations[1:] @ data.rotations[0].T
    error = relative @ target.transpose(-2, -1)
    skew = error - error.transpose(-2, -1)
    sine = torch.linalg.vector_norm(skew, dim=(-2, -1)) / (8 ** 0.5)
    cosine = (error.diagonal(dim1=-2, dim2=-1).sum(-1) - 1) / 2
    degrees = torch.atan2(sine, cosine).rad2deg().mean()
    return (relative - target).square().sum((-2, -1)).mean() / 2, degrees


def measurements(heads: Projections, data: Cached) -> dict[str, Tensor]:
    """Per-tuple losses and readouts. Fit one log scale across all four views."""
    rotation, log_z = heads(data)
    loss, degrees = rotation_metrics(rotation, data)
    valid = data.depth > 0
    counts = valid.sum((1, 2))
    # Rendered fixtures always have valid pixels in each image.
    residual = (log_z - data.depth.clamp_min(1e-8).log()) * valid
    centered = (residual - residual.sum() / counts.sum()) * valid
    return {
        "rotation_deg": degrees,
        "depth_absrel": (centered.expm1().abs().sum((1, 2)) / counts).mean(),
        "rotation_loss": loss,
        "depth_loss": (centered.square().sum((1, 2)) / counts).mean(),
    }
