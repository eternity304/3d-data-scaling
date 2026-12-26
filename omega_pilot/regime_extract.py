"""One GPU feature pass per tuple. Store compact private projection inputs."""

import hashlib
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path

import torch

from .balanced_run import write
from .model import cache, load, measurements
from .regimes import STUDIES, configurations
from .rotation import readout
from .run import CHECKPOINT, SEED, SIZE
from .scene import render


def prepare(view):
    scene = render(view.seed, view.baseline, SIZE)
    metadata = dict(**asdict(view), focal=scene.focal,
                    anchor=hashlib.sha256(scene.rgb[0].tobytes()).hexdigest(),
                    rgb=hashlib.sha256(scene.rgb.tobytes()).hexdigest())
    return scene, metadata


@torch.no_grad()
def extract(root: Path) -> None:
    start = time.monotonic()
    torch.manual_seed(SEED)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    model, heads = load(Path(os.environ["GEOMETRY_ROOT"]) / "checkpoints" / CHECKPOINT)
    linear = heads.camera
    w = torch.cat((linear.weight, linear.bias[:, None]), dim=1)[3:7].T.cpu().contiguous()
    with ThreadPoolExecutor(max_workers=3) as workers:
        for pool in STUDIES:
            features, targets, expected, manifest = [], [], [], []
            for scene, meta in workers.map(prepare, configurations(pool)):
                if len(manifest) % 2 and manifest[-1]["anchor"] != meta["anchor"]:
                    raise ValueError("pair lost its shared anchor")
                data = cache(model, heads, scene)
                features.append(data.camera[0].cpu())
                targets.append(data.rotations[1:] @ data.rotations[0].T)
                expected.append(measurements(heads, data)["rotation_deg"])
                manifest.append(meta)
            x = torch.stack(features)
            x = torch.cat((x, torch.ones_like(x[..., :1])), -1)
            targets = torch.stack(targets).cpu()
            _, replay = readout(w[None], x[None], targets[None])
            reference = torch.stack(expected).cpu()
            torch.testing.assert_close(replay[0], reference, atol=2e-5, rtol=1e-5)
            torch.save(dict(weights=w, features=x, target=targets), root / f"cache-{pool}.pt")
            write(root / f"inputs-{pool}.json", dict(views=manifest,
                  max_replay_deg=float((reference-replay[0]).abs().max())))
            print(f"Verified {pool} after {time.monotonic()-start:.1f}s", flush=True)
    record = dict(job=os.environ["SLURM_JOB_ID"], model=CHECKPOINT, size=SIZE,
                  seed=SEED, torch=torch.__version__, elapsed=time.monotonic()-start,
                  device=torch.cuda.get_device_name(), peak_mib=torch.cuda.max_memory_allocated()/2**20)
    write(root / "complete.json", record)
    print(record, flush=True)


if __name__ == "__main__":
    extract(Path(sys.argv[1]))
