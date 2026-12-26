"""Cache once on a B200, then compare matched assignments on one CPU thread."""

import argparse
import hashlib
import json
import os
import time
from dataclasses import asdict
from pathlib import Path

import torch

from .balance import ORDERS, POOLS, arm_indices, views
from .model import cache, load, measurements
from .rotation import forecast, gradients, intervene, readout
from .run import CHECKPOINT, RATES, SEED, SIZE
from .scene import overlap, render


def write(path: Path, payload: object) -> None:
    with path.open("x") as stream:
        json.dump(payload, stream, allow_nan=False)
        stream.write("\n")


@torch.no_grad()
def extract(root: Path) -> None:
    model, heads = load(Path(os.environ["GEOMETRY_ROOT"]) / "checkpoints" / CHECKPOINT)
    linear = heads.camera
    weights = torch.cat((linear.weight, linear.bias[:, None]), dim=1)[3:7].T.cpu().contiguous()
    for pool in POOLS:
        features, targets, manifest, expected = [], [], [], []
        for view in views(pool):
            scene = render(view.seed, view.baseline, SIZE)
            record = cache(model, heads, scene)
            features.append(record.camera[0].cpu())
            targets.append(record.rotations[1:] @ record.rotations[0].T)
            expected.append(measurements(heads, record)["rotation_deg"])
            manifest.append(dict(**asdict(view), focal=scene.focal, visibility=overlap(scene),
                                 rgb_sha256=hashlib.sha256(scene.rgb.tobytes()).hexdigest()))
        x = torch.stack(features)
        x = torch.cat((x, torch.ones_like(x[..., :1])), -1)
        target = torch.stack(targets).cpu()
        _, observed = readout(weights[None], x[None], target[None])
        reference = torch.stack(expected).cpu()
        torch.testing.assert_close(observed[0], reference, atol=2e-5, rtol=1e-5)
        data = dict(weights=weights, features=x, target=target,
                    yaw=torch.atan2(target[..., 0, 2].abs(), target[..., 0, 0]).mean(-1),
                    visibility=torch.tensor([m["visibility"] for m in manifest]))
        torch.save(data, root / f"cache-{pool}.pt")
        write(root / f"inputs-{pool}.json", dict(views=manifest, angles=reference.tolist(),
              max_replay_deg=float((observed[0] - reference).abs().max())))
        print(f"Verified pool {pool}", flush=True)


def evaluate(root: Path, output: Path) -> None:
    pools = [torch.load(root / f"cache-{p}.pt", map_location="cpu", weights_only=True) for p in POOLS]
    contexts, predictions = [], []
    for pool, data in enumerate(pools):
        _, other_query = gradients(pools[(pool + 1) % len(pools)])
        for order in ORDERS:
            indices = torch.tensor(arm_indices(pool)).reshape(-1, 4, 4)[:, order]
            for method in RATES:
                contexts.append((data, indices, method))
                predictions.append(dict(pool=pool, order=order, method=method,
                                        predicted=forecast(data, indices, method, other_query)))
    write(output / "predictions.json", predictions)
    results = [intervene(*context) for context in contexts]
    if intervene(*contexts[0]) != results[0]:
        raise ValueError("non-reproducible CPU replay")
    write(output / "outcomes.json", results)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--from-cache", type=Path)
    args = parser.parse_args()
    start = time.monotonic()
    torch.manual_seed(SEED)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    args.output.mkdir(exist_ok=True)
    if args.from_cache is None:
        extract(args.output)
    extracted = time.monotonic()
    evaluate(args.from_cache or args.output, args.output)
    stats = dict(job=os.environ.get("SLURM_JOB_ID"), torch=torch.__version__, seed=SEED,
                 rates=RATES, arms=2*len(ORDERS)*len(POOLS)*len(arm_indices(0)),
                 extract_seconds=extracted-start, replay_seconds=time.monotonic()-extracted,
                 peak_mib=torch.cuda.max_memory_allocated()/2**20 if not args.from_cache else None)
    write(args.output / "complete.json", stats)
    print(stats, flush=True)


if __name__ == "__main__":
    main()
