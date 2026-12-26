"""Run a paired, one-pass intervention. Write scores before fitting any arm."""

import hashlib
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import torch

from . import design
from .model import Cached, Projections, cache, load, measurements
from .scene import overlap, render

LR = 1e-5
BATCH = 4
SIZE = 416
SEED = 530
CHECKPOINT = "vggt_omega_1b_416_reproduce.pt"


def save(path: Path, record: object) -> None:
    path.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")


def gradient(heads: Projections, loss: torch.Tensor) -> torch.Tensor:
    parts = torch.autograd.grad(loss, tuple(heads.parameters()), allow_unused=True)
    return torch.cat([
        g.reshape(-1) if g is not None else torch.zeros_like(p).reshape(-1)
        for g, p in zip(parts, heads.parameters(), strict=True)
    ])


def train_loss(metrics):
    return metrics["rotation_loss"] + metrics["depth_loss"]


def score(heads: Projections, train: list[Cached], queries: list[Cached]) -> list[dict]:
    targets = {}
    for key in ("rotation_deg", "depth_absrel"):
        loss = torch.stack([measurements(heads, q)[key] for q in queries]).mean()
        targets[key] = gradient(heads, loss)
    rows = []
    for sample in train:
        metrics = measurements(heads, sample)
        loss = train_loss(metrics)
        g = gradient(heads, loss)
        row = {"loss": loss.item(), "norm": g.norm().item()}
        for key, query in targets.items():
            row[f"dot_{key}"] = g.dot(query).item()
            row[f"cos_{key}"] = torch.cosine_similarity(g, query, dim=0).item()
        rows.append(row)
    return rows


@torch.no_grad()
def evaluate(heads: Projections, samples: list[Cached]) -> list[dict]:
    return [{k: v.item() for k, v in measurements(heads, x).items()} for x in samples]


def adapt(heads: Projections, samples: list[Cached], order: list[int]) -> list[float]:
    optimizer = torch.optim.AdamW(heads.parameters(), lr=LR, weight_decay=0.0, foreach=False)
    losses = []
    for start in range(0, len(order), BATCH):
        batch = order[start:start + BATCH]
        optimizer.zero_grad(set_to_none=True)
        loss = torch.stack([train_loss(measurements(heads, samples[i])) for i in batch]).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(heads.parameters(), float("inf"), error_if_nonfinite=True)
        optimizer.step()
        losses.append(loss.item())
    return losses


def run(output: Path) -> None:
    started = time.monotonic()
    torch.manual_seed(SEED)
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    design.validate_splits(design.TRAIN, design.SCORE, design.DEV)
    model, heads = load(Path(os.environ["GEOMETRY_ROOT"]) / "checkpoints" / CHECKPOINT)
    initial = {k: p.detach().clone() for k, p in heads.state_dict().items()}
    settings = dict(torch=torch.__version__, cuda=torch.version.cuda, device=torch.cuda.get_device_name(),
                    lr=LR, size=SIZE, batch=BATCH, seed=SEED, checkpoint=CHECKPOINT,
                    trainable={k: p.numel() for k, p in model.named_parameters() if p.requires_grad},
                    parameters=sum(p.numel() for p in model.parameters()), job=os.environ["SLURM_JOB_ID"])
    save(output / "settings.json", settings)
    print(settings, flush=True)

    manifest = []
    train, queries, dev = [], [], []
    for split, seeds, dest in (("train", design.TRAIN, train), ("score", design.SCORE, queries),
                               ("dev", design.DEV, dev)):
        for index, seed in enumerate(seeds):
            baselines = design.BASELINES if split == "train" else (design.BASELINES[index % 2],)
            for baseline in baselines:
                scene = render(seed, baseline, SIZE)
                if (scene.depth > 0).sum((1, 2)).min() == 0:
                    raise ValueError("all-invalid view")
                data = cache(model, heads, scene)
                dest.append(data)
                metadata = dict(split=split, seed=seed, baseline=baseline, focal=scene.focal,
                                camera_from_world=scene.poses.tolist(), visibility=overlap(scene),
                                valid_fraction=float((scene.depth > 0).mean()),
                                rgb_sha256=hashlib.sha256(scene.rgb.tobytes()).hexdigest(),
                                depth_sha256=hashlib.sha256(scene.depth.tobytes()).hexdigest())
                manifest.append(metadata)
                if len(manifest) == 1:
                    again = cache(model, heads, render(seed, baseline, SIZE))
                    gradients = []
                    for example in (data, again):
                        gradients.append(gradient(heads, train_loss(measurements(heads, example))))
                    torch.testing.assert_close(gradients[0], gradients[1])
                    torch.testing.assert_close(data.camera, again.camera)
                    torch.testing.assert_close(data.dense, again.dense)
                    print("Feature and gradient replay passed", flush=True)
        print("Rendered and verified", split, len(dest), flush=True)
    save(output / "manifest.json", manifest)
    masks = design.assignments()
    scores = score(heads, train, queries)
    original = evaluate(heads, train + queries + dev)
    save(output / "pre.json", dict(scores=scores, original=original, masks=masks))
    print("Scored before intervention", flush=True)
    runs = []
    for rep, seed in enumerate(design.ORDER_SEEDS):
        order = list(range(len(design.TRAIN)))
        random.Random(seed).shuffle(order)
        for pair, mask in enumerate(masks[:8 if rep == 0 else 4]):
            for arm, bits in enumerate((mask, design.complement(mask))):
                heads.load_state_dict(initial)
                selected = [train[2*i + bit] for i, bit in enumerate(bits)]
                losses = adapt(heads, selected, order)
                post = evaluate(heads, queries + dev)
                runs.append(dict(pair=pair, arm=arm, bits=bits, seed=seed, order=order,
                                 losses=losses, post=post))
                if len(runs) == 1:
                    # Verify a post-update end-to-end forward against the cached path.
                    check = cache(model, heads, render(design.SCORE[0], design.BASELINES[0], SIZE))
                    assert evaluate(heads, [check])[0] == post[0]
                    heads.load_state_dict(initial)
                    repeated = adapt(heads, selected, order)
                    repeat_post = evaluate(heads, queries + dev)
                    deltas = {k: max(abs(x[k] - y[k]) for x, y in zip(post, repeat_post, strict=True))
                              for k in post[0]}
                    deltas["train"] = max(abs(x-y) for x, y in zip(losses, repeated, strict=True))
                    print("Repeat maximum differences", deltas, flush=True)
                    save(output / "repeat.json", deltas)
                    if losses != repeated or post != repeat_post:
                        raise RuntimeError("first arm did not replay exactly")
                    print("Full forward and exact duplicate arm passed", flush=True)
            save(output / "arms.json", runs)
    heads.load_state_dict(initial)
    assert original == evaluate(heads, train + queries + dev)
    torch.cuda.synchronize()
    stats = dict(elapsed_seconds=time.monotonic() - started,
                 peak_allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
                 arms=len(runs), steps=sum(len(r["losses"]) for r in runs),
                 replay_steps=len(repeated), restored=True)
    save(output / "complete.json", stats)
    print(stats, flush=True)


if __name__ == "__main__":
    run(Path(os.environ["PILOT_OUTPUT"]))
