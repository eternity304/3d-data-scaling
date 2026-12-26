"""Standalone SVG of spatial specificity and the matched controls."""

import json
import sys
from pathlib import Path


def plot(summary: dict) -> str:
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="940" height="775" '
           'viewBox="0 0 940 775" font-family="DejaVu Sans, sans-serif">',
           '<title>Top-one patch retrieval by displacement and model layer</title>',
           '<rect width="940" height="775" fill="#f8fafc"/>']

    def text(x, y, label, size=14, anchor="start", color="#18324a", weight=400):
        svg.append(f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}" '
                   f'fill="{color}" font-weight="{weight}">{label}</text>')

    def rule(y):
        svg.append(f'<path d="M30,{y} H910" stroke="#c4d3df"/>')

    text(32, 39, "Which patch sees the same point?", 24, weight=700)
    text(32, 66, "Top-one retrieval (%)   /   32 layouts   /   64 candidates   /   random choice 1.56%", 15)
    text(316, 105, "Under 4 px", anchor="middle", weight=700)
    text(438, 105, "4 to &lt;8 px", anchor="middle", weight=700)
    text(718, 105, "At least 8 px", anchor="middle", weight=700)
    text(34, 135, "Feature or control", weight=700)
    for i, label in enumerate(("Trained", "Trained", "Trained", "Initial", "Swapped")):
        text(316+122*i, 135, label, anchor="middle")
    rule(148)
    layers = summary["models"]["2000"]["layers"]
    initial = summary["models"]["0"]["layers"]
    controls = summary["controls"]
    names = [("fixed", "Same grid location"), ("rgb", "Flat RGB"), ("votes", "Exact color votes"),
             ("embed", "Patch projection"), ("position", "Position added"),
             ("local1", "Local block 1"), ("cross1", "Cross block 1"),
             ("local2", "Local block 2"), ("cross2", "Cross block 2"),
             ("local3", "Local block 3"), ("cross3", "Cross block 3"),
             ("local4", "Local block 4"), ("norm", "Final features"),
             ("attention1", "Attention 1"), ("attention2", "Attention 2"),
             ("attention3", "Attention 3")]
    y = 171
    for name, label in names:
        if name in ("embed", "attention1"):
            rule(y-13)
            y += 10
        if name == "fixed":
            native = summary["identity"]
            swap = early = None
        else:
            row = controls[name] if name in controls else layers[name]
            native, swap = row["intact"], row["mismatch"]["far"]
            early = initial[name]["intact"]["far"] if name in initial else None
        text(34, y, label, weight=700 if name == "norm" else 400)
        for i, value in enumerate([native["near"], native["middle"], native["far"], early, swap]):
            x = 316+122*i
            if value is None:
                text(x, y, "–", anchor="middle", color="#8b9aab")
                continue
            shade = .06+.92*value**.5
            svg.append(f'<rect x="{x-56}" y="{y-19}" width="112" height="25" rx="3" '
                       f'fill="#03645f" fill-opacity="{shade:.3f}"/>')
            text(x, y, f"{100*value:.2f}", anchor="middle", weight=700 if name == "norm" else 400,
                 color="white" if shade >= .61 else "#122f42")
        y += 30
    rule(683)
    text(34, 710, "Trained rows average two 2,000-scene runs. Controls in the first three rows use only image inputs or location.", 13)
    text(34, 733, "Swapped changes the support textures before inference. Scores use visible centers with at least half-patch agreement.", 13)
    text(34, 755, "Darker shading indicates higher accuracy. Attention scores are conditioned on one support view at a time.", 13)
    return "\n".join(svg+["</svg>"])


if __name__ == "__main__":
    print(plot(json.loads(Path(sys.argv[1]).read_text())))
