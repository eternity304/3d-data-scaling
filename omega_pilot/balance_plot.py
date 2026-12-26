"""Visualize paired camera outcomes and the separate point-learning diagnostic."""

import json
import sys
from pathlib import Path


def plot(data):
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="1010" height="530" '
           'viewBox="0 0 1010 530" font-family="DejaVu Sans, sans-serif">',
           '<title>Trillium motion balance pilot, final joint pose counts and camera controls</title>',
           '<rect width="1010" height="530" fill="#f7fafc"/>']
    ink, slate = "#172f45", "#455a70"
    colors = {"random": "#24549a", "balanced": "#007362"}

    def text(x, y, value, size=14, weight=400, color=ink, anchor="start"):
        svg.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" '
                   f'fill="{color}" text-anchor="{anchor}">{value}</text>')

    def bar(x, y, width, height, color):
        svg.append(f'<rect x="{x}" y="{y}" width="{width}" height="{height}" fill="{color}"/>')

    text(32, 43, "Motion balance and camera learning on Trillium", 25, 700)
    text(32, 72, "Four paired seeds   /   1,000 updates per run   /   5.12 million patch tokens per run", 15, color=slate)
    for x, (policy, color) in zip((32, 217), colors.items(), strict=True):
        bar(x, 95, 13, 13, color)
        text(x+21, 107, policy.capitalize()+" batches", 14, 600, color)
    text(32, 155, "Joint passes per 3,072 camera pairs", 18, 700)
    text(531, 155, "Mean predicted rotation", 18, 700)
    text(32, 179, "Pass requires rotation ≤2° and travel direction ≤15°.", 14, color=slate)
    text(531, 179, "Degrees of motion, averaged across seeds.", 14, color=slate)
    rows = {(a["seed"], a["policy"]): a for a in data["arms"]}
    for i, seed in enumerate(data["seeds"]):
        y = 218+i*63
        text(32, y+14, seed, 14, 600)
        for j, (key, color) in enumerate(colors.items()):
            n = round(rows[seed, key]["final"]["joint"]*3072)
            bar(103, y+19*j-9, n*39, 13, color)
            text(112+n*39, y+19*j+3, n, 14, 700, color)
    truth = data["averages"]["random"]["stationary"]
    for i, (name, value, color) in enumerate([("True", truth, slate)]+[
            (key.capitalize(), data["averages"][key]["predicted_turn"], color) for key, color in colors.items()]):
        y = 220+38*i
        text(531, y+4, name, 14, 600)
        bar(626, y-10, 270*value/truth, 15, color)
        text(969, y+4, f"{value:.3f}°", 14, 700, color, "end")
    text(531, 351, "Mean 3D point error", 18, 700)
    text(531, 379, "Initialization", 14, color=slate)
    text(699, 379, "Random", 14, color=slate)
    text(851, 379, "Balanced", 14, color=slate)
    initial = sum(a["history"][0]["point"] for a in data["arms"])/len(data["arms"])
    text(531, 408, f'{initial:.5f}', 18, 600)
    for x, (key, color) in zip((699, 851), colors.items(), strict=True):
        text(x, 408, f'{data["averages"][key]["point"]:.5f}', 18, 600, color)
    bar(32, 454, 943, 1, "#c4d0dc")
    gap = data["paired"]["joint"]
    text(32, 483, f'Balanced minus random joint success   {100*gap["mean"]:+.3f} percentage points'
         f'   (95% interval {100*gap["low"]:+.3f} to {100*gap["high"]:+.3f})', 15, 600)
    text(32, 508, "Intervals resample the 32 evaluation layouts and condition on the four training seeds.", 14, color=slate)
    return "\n".join(svg+["</svg>"])


if __name__ == "__main__":
    print(plot(json.loads(Path(sys.argv[1]).read_text())))
