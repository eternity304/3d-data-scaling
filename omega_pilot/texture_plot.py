"""Draw per-seed transfers and angular errors from the archived metrics."""

import json
import sys
from pathlib import Path


def plot(data: dict) -> str:
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="544" '
           'viewBox="0 0 1000 544" font-family="DejaVu Sans, sans-serif">',
           '<title>Matched texture policies and held-out camera recovery</title>',
           '<rect width="1000" height="544" fill="#f7fafc"/>']
    ink, slate = "#172f45", "#455a70"
    colors = {"fixed": "#26599a", "diverse": "#007364"}

    def text(x, y, label, size=14, color=ink, weight=400, anchor="start"):
        svg.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" '
                   f'font-weight="{weight}" text-anchor="{anchor}">{label}</text>')

    def rect(x, y, w, h, color):
        svg.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{color}"/>')

    arms = data["arms"]
    seeds = sorted({k.split("-")[0] for k in arms})
    panels = ("fresh", "novel")
    peak = max(1, max(r[p]["joint"] for r in arms.values() for p in panels))
    text(32, 42, "Does training with more textures improve camera recovery?", 24, weight=700)
    text(32, 72, "Four paired seeds   /   1,000 updates each   /   768 camera pairs per evaluation panel", 15, slate)
    for x, (k, label) in zip((32, 210), (("fixed", "One texture"), ("diverse", "Ten textures")), strict=True):
        rect(x, 95, 14, 14, colors[k])
        text(x+22, 108, label, 15, colors[k], 600)
    truth = next(iter(arms.values()))["fresh"]["stationary"]
    text(962, 108, f"Stationary error  {truth:.2f}°", 15, slate, 600, "end")
    for x, key, label in ((32, "fresh", "New textures, known layouts"),
                          (522, "novel", "New textures, new layouts")):
        text(x, 157, label, 19, weight=700)
        text(x, 188, "Seed", color=slate)
        text(x+78, 188, "Joint passes", color=slate)
        text(x+330, 188, "Error", color=slate, anchor="end")
        text(x+434, 188, "Pred. turn", color=slate, anchor="end")
        for i, seed in enumerate(seeds):
            y = 220 + 63*i
            rect(x, y-20, 436, 1, "#c9d5e2")
            text(x, y+11, seed, weight=600)
            for j, (policy, color) in enumerate(colors.items()):
                row = arms[f"{seed}-{policy}"][key]
                z = y + j*23
                w = 150*row["joint"]/peak
                rect(x+78, z-10, w, 10, color)
                text(x+86+w, z, row["joint"], 14, color, 700)
                text(x+330, z, f'{row["angle"]:.2f}°', 14, color, 600, "end")
                text(x+434, z, f'{row["predicted_turn"]:.2f}°', 14, color, 600, "end")
    rect(32, 458, 930, 1, "#c9d5e2")
    text(32, 486, f"Counts use a shared scale from 0 to {peak}. A pass requires ≤2° rotation and ≤15° direction error.", 14, slate)
    text(32, 512, "Error and predicted turn are means over all supports. Lower error is better.", 14, slate)
    return "\n".join(svg+["</svg>"])+"\n"


if __name__ == "__main__":
    print(plot(json.loads(Path(sys.argv[1]).read_text())), end="")
