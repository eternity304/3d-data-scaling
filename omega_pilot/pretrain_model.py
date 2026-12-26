"""Small multi-view transformer trained jointly for camera and patch geometry."""

from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .pretrain_data import PATCH, SIDE


@dataclass(frozen=True)
class Geometry:
    rotation: Tensor      # [B, V, 3, 3] camera from anchor
    translation: Tensor   # [B, V, 3]
    depth: Tensor         # [B, V, H, W]
    focal: Tensor         # [B], divided by image width

    def points(self) -> Tensor:
        grid = torch.arange(PATCH//2, SIDE, PATCH, device=self.depth.device)
        y, x = torch.meshgrid((grid+.5)/SIDE-.5, (grid+.5)/SIDE-.5, indexing="ij")
        uv = torch.stack([x, y], dim=-1).reshape(1, 1, -1, 2)
        z = self.depth.flatten(2).unsqueeze(-1)
        xyz = torch.cat([z*uv/self.focal[:, None, None, None], z], dim=-1)
        return (xyz-self.translation.unsqueeze(-2)) @ self.rotation


def quaternion_matrix(vector: Tensor) -> Tensor:
    """Map (1, x, y, z) to SO(3), with identity at zero."""
    x, y, z = vector.unbind(-1)
    zero = torch.zeros_like(x)
    k = torch.stack([zero, -z, y, z, zero, -x, -y, x, zero], -1).unflatten(-1, (3, 3))
    factor = 2/(1+vector.square().sum(-1, keepdim=True))
    return torch.eye(3, device=vector.device) + factor.unsqueeze(-1)*(k + k @ k)


class Block(nn.Module):
    def __init__(self, width: int, heads: int):
        super().__init__()
        self.heads = heads
        self.qkv = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width*3))
        self.proj = nn.Linear(width, width)
        self.mlp = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 4*width),
                                 nn.GELU(), nn.Linear(4*width, width))

    def forward(self, tokens: Tensor) -> Tensor:
        b, n, d = tokens.shape
        q, k, v = self.qkv(tokens).view(b, n, 3, self.heads, d//self.heads).permute(2, 0, 3, 1, 4)
        mix = F.scaled_dot_product_attention(q, k, v)
        x = tokens + self.proj(mix.transpose(1, 2).reshape(b, n, d))
        return x + self.mlp(x)


class SmallGeometry(nn.Module):
    """Each view has one camera token, two registers and a grid of patches."""

    def __init__(self, width: int = 64, heads: int = 4, pairs: int = 4):
        super().__init__()
        if width % heads or pairs < 1:
            raise ValueError("invalid attention configuration")
        self.embed = nn.Conv2d(3, width, PATCH, PATCH)
        self.position = nn.Parameter(torch.randn(1, (SIDE//PATCH)**2, width)*.02)
        self.special = nn.Parameter(torch.randn(2, 3, width)*.02)
        self.local = nn.ModuleList(Block(width, heads) for _ in range(pairs))
        self.cross = nn.ModuleList(Block(width, heads) for _ in range(pairs))
        self.norm = nn.LayerNorm(width)
        self.camera = nn.Linear(width, 7)
        self.depth = nn.Linear(width, 1)
        for layer in (self.camera, self.depth):
            nn.init.normal_(layer.weight, std=.002)
            nn.init.zeros_(layer.bias)

    def forward(self, images: Tensor, *, mix_views: bool = True) -> Geometry:
        """Optionally isolate attention per view while retaining the camera readout."""
        b, v = images.shape[:2]
        patches = self.embed(images.flatten(0, 1)*2-1).flatten(2).transpose(1, 2)
        tokens = torch.cat([self.special[:1], self.special[1:].expand(v-1, -1, -1)])
        x = torch.cat([tokens.repeat(b, 1, 1), patches+self.position], 1)
        for i, (local, cross) in enumerate(zip(self.local, self.cross)):
            x = local(x)
            group = b if mix_views else b*v
            if i % 4 == 3:
                # Limit one in four cross-view blocks to the camera and registers.
                summary = cross(x[:, :3].reshape(group, -1, x.shape[-1]))
                x = torch.cat([summary.reshape(b*v, 3, -1), x[:, 3:]], 1)
            else:
                x = cross(x.reshape(group, -1, x.shape[-1])).reshape_as(x)
        x = self.norm(x).unflatten(0, (b, v))
        camera = self.camera(x[:, :, 0])
        relative = .1*(camera[:, :, :6]-camera[:, :1, :6])
        depth = self.depth(x[:, :, 3:]).squeeze(-1).unflatten(-1, (SIDE//PATCH,)*2)
        return Geometry(quaternion_matrix(relative[:, :, :3]), relative[:, :, 3:],
                        depth.clamp(-3, 3).exp(), camera[:, :, 6].mean(1).clamp(-1, 1).exp())


def camera_terms(pred: Geometry, target: Geometry) -> tuple[Tensor, Tensor, Tensor]:
    """Relative rotation error and support-only rotation and translation MSE."""
    error = pred.rotation[:, 1:] @ target.rotation[:, 1:].transpose(-1, -2)
    r = (error-torch.eye(3, device=error.device)).square().mean((1, 2, 3))
    t = (pred.translation[:, 1:]-target.translation[:, 1:]).square().mean((1, 2))
    return error, r, t


def metrics(pred: Geometry, target: Geometry) -> dict[str, Tensor]:
    """Per-clip values so deletion replay can retain the original denominator."""
    error, r, t = camera_terms(pred, target)
    d = (pred.depth.log()-target.depth.log()).abs().mean((1, 2, 3))
    f = (pred.focal.log()-target.focal.log()).square()
    point = (pred.points()-target.points()).norm(dim=-1).mean((1, 2))
    sine = (error-error.transpose(-1, -2)).norm(dim=(-2, -1))/(8**.5)
    cosine = (error.diagonal(dim1=-2, dim2=-1).sum(-1)-1)/2
    angle = torch.rad2deg(torch.atan2(sine, cosine)).mean(1)
    return dict(loss=point+d+10*r+10*t+f, point=point, log_depth=d, angle=angle,
                translation_rmse=t.sqrt(), log_focal=f.sqrt())
