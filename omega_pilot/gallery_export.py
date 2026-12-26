"""Export lossless gallery inputs, calibrated labels, and the preview plate."""

import argparse
import hashlib
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from .gallery import HELD_OUT, PREVIEW, Condition, Gallery, conditions, render
from .scene import overlap


def export(folder: Path, seed: int, condition: Condition) -> None:
    """Write one complete, non-overwriting example in OpenCV coordinates."""
    if seed not in (PREVIEW, *HELD_OUT):
        raise ValueError("unregistered scene")
    item = render(seed, condition)
    scene = item.views
    folder.mkdir(parents=True, exist_ok=False)
    data = folder / "views.npz"
    k = np.array([[scene.focal, 0., 208.], [0., scene.focal, 208.], [0., 0., 1.]])
    np.savez_compressed(data, rgb=scene.rgb, depth=scene.depth, camera_from_world=scene.poses,
                        intrinsics=k, instances=item.instances)
    info = dict(seed=seed, split="preview" if seed == PREVIEW else "test",
                condition=asdict(condition), names=item.names, overlap=overlap(scene),
                sha256=hashlib.sha256(data.read_bytes()).hexdigest())
    (folder / "manifest.json").write_text(json.dumps(info, indent=2, allow_nan=False) + "\n")


def plate(path: Path, font_dir: Path) -> None:
    """Illustrate only the non-test fixture. Pixels are rendered from 3D."""
    from PIL import Image, ImageDraw, ImageFont

    size = 272
    canvas = Image.new("RGB", (1240, 832), "#f7f4ec")
    draw = ImageDraw.Draw(canvas)

    def label(x, y, text, px=16, color="#203c42", bold=False):
        face = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
        draw.text((x, y), text, fill=color, font=ImageFont.truetype(str(font_dir/face), px))

    def rgb(item: Gallery, index: int):
        return item.views.rgb[index].transpose(1, 2, 0)

    def panel(i, title, pixels):
        x, y = 40 + (i % 4)*296, 120 + (i//4)*344
        canvas.paste(Image.fromarray(np.rint(255 * pixels).astype(np.uint8)), (x, y))
        label(x, y+283, title, 16, bold=True)

    label(40, 23, "Gallery  /  controlled multi-view test", 32, bold=True)
    label(40, 74, "PREVIEW  41000      •      One common anchor      •      Four calibrated views per tuple", 17)
    label(972, 36, "VGGT-Ω     /     GEOMETRY", 15, "#a04428", True)
    base = render(PREVIEW, Condition(.65, .65, True, False), size)
    for i, name in enumerate(("Anchor", "Support 1   /   −0.65 m", "Support 2   /   +0.36 m",
                              "Support 3   /   +0.81 m")):
        panel(i, name, rgb(base, i))
    label(40, 430, "CONTROLS AT SUPPORT 1", 14, "#a04428", True)
    controls = ((Condition(.10, .65, True, False), "Shorter travel, same yaw"),
                (Condition(.65, .10, True, False), "Less yaw, same travel"),
                (Condition(.65, .65, False, False), "Remove foreground screen"))
    for j, (condition, name) in enumerate(controls, 4):
        panel(j, name, rgb(render(PREVIEW, condition, size), 1))
    t = np.clip((base.views.depth[1] - 2.) / 5.5, 0., 1.)
    near = np.array([.98, .81, .42])
    far = np.array([.07, .18, .31])
    panel(7, "Depth   /   warm is near", near+(far-near)*t[..., None])
    label(40, 793, "Each pixel has an instance ID and optical-axis depth in metres. The preview is excluded from the test split.", 16)
    canvas.save(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, default=PREVIEW)
    parser.add_argument("--condition", type=int, choices=range(16), default=14)
    parser.add_argument("--plate-fonts", type=Path)
    args = parser.parse_args()
    if args.plate_fonts:
        if args.seed != PREVIEW:
            parser.error("the plate uses the preview seed only")
        plate(args.output, args.plate_fonts)
    else:
        export(args.output, args.seed, conditions()[args.condition])
