"""One forward pass per real scene, retaining only private camera features."""

import json
import os
import sys
from pathlib import Path
from time import monotonic

import torch
from vggt_omega.utils.pose_enc import encoding_to_camera

from .balanced_run import write
from .eth3d_benchmark import digest, frame_map
from .model import load
from .run import CHECKPOINT, SEED


@torch.inference_mode()
def extract(upstream: Path, prepared: Path, dest: Path) -> None:
    start = monotonic()
    torch.manual_seed(SEED)
    torch.set_num_threads(1)
    seal = json.loads((prepared/"seal.json").read_text())
    checkpoint = Path(os.environ["GEOMETRY_ROOT"]) / "checkpoints" / CHECKPOINT
    model, heads = load(checkpoint)
    linear = heads.camera
    w = torch.cat((linear.weight, linear.bias[:, None]), 1)[3:7].T.cpu().contiguous()
    inputs = []
    handle = linear.register_forward_pre_hook(lambda _, args: inputs.append(args[0].detach()))
    checks = {}
    try:
        for scene in frame_map(upstream):
            file = prepared/f"{scene}.pt"
            if digest(file) != seal[file.name]:
                raise ValueError(f"changed prepared data in {scene}")
            rgb = torch.load(file, weights_only=True, map_location="cpu").cuda()
            result = model(rgb)
            poses, _ = encoding_to_camera(result["pose_enc"], rgb.shape[-2:])
            if len(inputs) != 1:
                raise ValueError("expected one final camera projection")
            x = inputs.pop()[0].float().cpu()
            x = torch.cat([x, torch.ones_like(x[:, :1])], dim=1)
            reference = result["pose_enc"][0, :, 3:7].float().cpu()
            torch.testing.assert_close(x @ w, reference, rtol=1e-4, atol=1e-5)
            checks[scene] = float(((x @ w) - reference).abs().max())
            torch.save(dict(x=x, weights=w, poses=poses[0].cpu()), dest/f"{scene}.pt")
            del result, rgb
            print(f"Cached {scene} after {monotonic()-start:.1f}s", flush=True)
    finally:
        handle.remove()
    write(dest/"complete.json", dict(prepare=prepared.name, seal=digest(prepared/"seal.json"),
          checkpoint=CHECKPOINT, torch=torch.__version__, cuda=torch.version.cuda, seed=SEED,
          gpu=torch.cuda.get_device_name(), peak_mib=torch.cuda.max_memory_allocated()/2**20,
          elapsed=monotonic()-start, quaternion_checks=checks))


if __name__ == "__main__":
    extract(*map(Path, sys.argv[1:]))
