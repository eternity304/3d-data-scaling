"""Render aggregate deletion effects for the two cancellation diagnostics."""

import argparse
from pathlib import Path

import numpy as np

from .order_panel import archive, centered


def figure(full: np.ndarray, early: np.ndarray, late: np.ndarray, fixed: np.ndarray) -> str:
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 526" width="960" height="526">',
           '<title>Opposing deletion effects across 100 removal sets</title>',
           '<rect width="960" height="526" fill="#fafbf9"/>',
           '<g font-family="DejaVu Sans, sans-serif" fill="#173448">']

    def label(x, y, value, size=13, weight=400, anchor="middle", transform=""):
        svg.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" '
                   f'text-anchor="{anchor}" transform="{transform}">{value}</text>')

    label(38, 36, "Why deletion effects cancel", 23, 700, "start")
    label(38, 62, "Each point is one removal set, averaged over five schedules and 50 queries.", 15, 400, "start")

    def plot(cx, title, x_label, y_label, a, b, limit, color):
        label(cx, 102, title, 17, 700)
        radius, cy = 145, 276
        xy = [centered(arr).mean((0, 2))*1e6 for arr in (a, b)]
        if np.max(np.abs(xy)) > limit:
            raise ValueError("data exceed axis limits")
        for tick in (-limit, 0, limit):
            u = tick*radius/limit
            stroke = "#a5b7bb" if not tick else "#dbe2e2"
            svg.append(f'<path d="M{cx+u} 131v290 M{cx-radius} {cy-u}h290" stroke="{stroke}"/>')
            label(cx+u, 442, tick)
            label(cx-radius-11, cy-u+5, tick, anchor="end")
        svg.append(f'<path d="M{cx-radius} 131l290 290" stroke="#89583f" stroke-width="2" '
                   'stroke-dasharray="6 5"/>')
        for i, (x, y) in enumerate(zip(*xy, strict=True)):
            svg.append(f'<circle cx="{cx+x*radius/limit:.2f}" cy="{cy-y*radius/limit:.2f}" '
                       f'r="4.2" fill="{color}" fill-opacity=".68">'
                       f'<title>Removal {i} ({x:.3f}, {y:.3f})</title></circle>')
        label(cx, 468, x_label, 14, 600)
        label(cx-196, cy, y_label, 14, 600, transform=f"rotate(-90 {cx-196} {cy})")

    plot(252, "When examples were removed", "Epoch one only", "Epochs two to four only",
         early, late, 3, "#007976")
    plot(718, "How adaptive scaling responded", "Scaling fixed to the intact run",
         "Full minus fixed scaling", fixed, full-fixed, 12, "#435ba5")
    label(480, 505, "Axes show centered changes in chord loss × 10⁶. The dashed line marks exact cancellation.", 14)
    return "\n".join([*svg, "</g></svg>"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("archive", type=Path)
    parser.add_argument("effects", type=Path)
    args = parser.parse_args()
    outcomes, _, _ = archive(args.archive)
    with np.load(args.effects, allow_pickle=False) as data:
        print(figure(outcomes[1:], data["early"], data["late"], data["fixed"]))
