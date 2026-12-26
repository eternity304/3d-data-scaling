"""Local derivatives and finite changes on frozen camera features."""

from dataclasses import dataclass

import torch
from torch import Tensor
from vggt_omega.utils.rotation import quat_to_mat

ALPHAS = (-1., -.1, -.01, 0., .001, .01, .05, .1, .25, .5, 1.)
STEPS = (1, 2, 4, 8, 16, 32)
RATES = (1., .01)
NULL_SEED = 19300


@dataclass(frozen=True)
class Panel:
    x: Tensor
    rotations: Tensor

    @classmethod
    def anchored(cls, x: Tensor, relative: Tensor) -> "Panel":
        """The anchor frame sets the gauge for synthetic and SLAM labels."""
        identity = torch.eye(3, dtype=x.dtype).expand(len(x), 1, 3, 3)
        return cls(x, torch.cat((identity, relative), 1))

    def errors(self, weights: Tensor) -> Tensor:
        """Mean over pairs in degrees, preserving the scene axis."""
        i, j = torch.triu_indices(self.x.shape[1], self.x.shape[1], offset=1)
        target = self.rotations[:, j] @ self.rotations[:, i].mT
        poses = quat_to_mat(torch.einsum("qfc,bck->bqfk", self.x, weights))
        residual = (poses[:, :, j] @ poses[:, :, i].mT) @ target.mT
        sine = (residual - residual.mT).norm(dim=(-2, -1))/8**.5
        cosine = (residual.diagonal(dim1=-2, dim2=-1).sum(-1)-1)/2
        return torch.atan2(sine, cosine).rad2deg().mean(2)


def measure(panels: tuple[Panel, ...], weights: Tensor) -> Tensor:
    """Synthetic mean, real four-view mean and one column per DSLR scene."""
    synthetic, clip, dslr = panels
    return torch.cat((synthetic.errors(weights).mean(1, keepdim=True),
                      clip.errors(weights).mean(1, keepdim=True), dslr.errors(weights)), 1)


def gradients(panels: tuple[Panel, ...], initial: Tensor) -> Tensor:
    w = initial.detach().requires_grad_()
    values = measure(panels, w[None])[0]
    return torch.stack([torch.autograd.grad(value, w, retain_graph=True)[0] for value in values])


def directional(grads: Tensor, delta: Tensor) -> Tensor:
    return delta.flatten(1) @ grads.flatten(1).T


def lengths(delta: Tensor) -> Tensor:
    return delta.flatten(1).norm(dim=1)


def match(delta: Tensor, radii: Tensor) -> Tensor:
    norms = lengths(delta)
    if (norms == 0).any() or (radii < 0).any():
        raise ValueError("undefined direction or negative radius")
    return delta * (radii / norms)[:, None, None]


def check_directions(panels: tuple[Panel, ...], initial: Tensor, delta: Tensor,
                     grads: Tensor, eps: float = 1e-5) -> float:
    """Central differences at the pretrained head, without retraining."""
    plus = measure(panels, initial + eps*delta)
    minus = measure(panels, initial - eps*delta)
    finite = (plus-minus)/(2*eps)
    expected = directional(grads, delta)
    torch.testing.assert_close(expected, finite, atol=2e-7, rtol=2e-5)
    return float((expected-finite).abs().max())
