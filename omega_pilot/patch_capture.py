"""Read-only layer and attention measurements on the original frozen forward pass."""

from contextlib import ExitStack

import numpy as np
import torch
from torch.nn import functional as F

from .patch_geometry import COUNT, XY
from .pretrain_model import SmallGeometry


def cosine(tokens: torch.Tensor) -> torch.Tensor:
    x = F.normalize(tokens, dim=-1)
    return x[:, :1] @ x[:, 1:].transpose(-2, -1)


def attention(qkv: torch.Tensor, heads: int, *, per_head: bool = False) -> torch.Tensor:
    """Give each head equal weight after conditioning on one support's patches."""
    b, _, combined = qkv.shape
    size = combined//(3*heads)
    q, k, _ = qkv.reshape(b, 4, COUNT+3, 3, heads, size).permute(3, 0, 1, 4, 2, 5)
    logits = q[:, :1, :, 3:] @ k[:, 1:, :, 3:].transpose(-1, -2)
    maps = (logits/size**.5).softmax(-1)
    return maps if per_head else maps.mean(2)


@torch.inference_mode()
def capture(model: SmallGeometry, rgb: torch.Tensor, *, detail=False) -> tuple[dict, dict, torch.Tensor]:
    """Keep cosine scores, camera tokens and the original output for a replay check."""
    if model.training or len(model.cross) != 4 or rgb.shape[1] != 4:
        raise ValueError("expected the frozen four-block, four-view pilot")
    scores, camera = {}, {}
    b = len(rgb)

    def patches(name, tokens):
        if detail:
            tokens = tokens-tokens.mean(2, keepdim=True)
        scores[name] = cosine(tokens).numpy()

    def snapshot(name, tokens):
        x = tokens.reshape(b, 4, -1, tokens.shape[-1])
        if x.shape[2] > 3:
            patches(name, x[:, :, 3:])
        if name != "position":
            camera[name] = x[:, :, 0].numpy()

    def embedding(layer, inputs, out):
        x = out.flatten(2).transpose(1, 2)
        patches("embed", x.reshape(b, 4, COUNT, -1))

    def position(layer, inputs):
        snapshot("position", inputs[0])

    def block(name):
        def record(layer, inputs, out):
            snapshot(name, out)
        return record

    def query_key(name, heads):
        def record(layer, inputs, out):
            maps = attention(out, heads, per_head=detail).numpy()
            if detail:
                for h in range(heads):
                    scores[f"{name}_head{h+1}"] = maps[:, :, h]
            else:
                scores[name] = maps
        return record

    with ExitStack() as stack:
        stack.callback(model.embed.register_forward_hook(embedding).remove)
        stack.callback(model.local[0].register_forward_pre_hook(position).remove)
        for i, (local, cross) in enumerate(zip(model.local, model.cross, strict=True), 1):
            stack.callback(local.register_forward_hook(block(f"local{i}")).remove)
            stack.callback(cross.register_forward_hook(block(f"cross{i}")).remove)
            if i != 4:  # Last cross-view block only receives camera and register tokens.
                hook = cross.qkv.register_forward_hook(query_key(f"attention{i}", cross.heads))
                stack.callback(hook.remove)
        stack.callback(model.norm.register_forward_hook(block("norm")).remove)
        prediction = model(rgb)
    return scores, camera, prediction.rotation


def retrieval(scores: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Fractional top-one credit for ties and mean signed image displacement."""
    if not np.isfinite(scores).all():
        raise ValueError("nonfinite affinities")
    best = scores.max(-1, keepdims=True)
    ties = scores == best
    count = ties.sum(-1)
    hits = np.take_along_axis(ties, target.clip(0)[..., None], axis=-1)[..., 0]
    credit = (hits & (target >= 0))/count
    # No truth or visibility filtering in this independent motion readout.
    matched = (ties @ XY.astype(np.float32))/count[..., None]
    flow = (XY-matched).mean(axis=-2)
    return credit, flow
