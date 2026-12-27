"""Display the intact-view advantage against two matched controls."""

import json
import sys
from pathlib import Path


def plot(data: dict) -> str:
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="1030" height="555" '
           'viewBox="0 0 1030 555" font-family="DejaVu Sans, sans-serif">',
           '<title>Anchor point error with three distinct support images</title>',
           '<rect width="1030" height="555" fill="#f7fafc"/>']
    ink, muted = "#152f42", "#425f74"
    groups = data["groups"]
    labels = ("200 layouts", "2,000 layouts", "Random batches", "Balanced batches",
              "One texture", "Ten textures")
    controls = ("repeat", "redundant")
    colors = ("#186c81", "#99510f")

    def text(x, y, label, size=14, color=ink, weight=400, anchor="start"):
        svg.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" '
                   f'font-weight="{weight}" text-anchor="{anchor}">{label}</text>')

    def line(x, y, x2, y2, color="#cedbe4", width=1):
        svg.append(f'<line x1="{x}" x2="{x2}" y1="{y}" y2="{y2}" stroke="{color}" '
                   f'stroke-width="{width}"/>')

    text(32, 43, "Do three distinct supports improve anchor reconstruction?", 25, weight=700)
    text(32, 75, "Positive values favor distinct views. Each dot is one checkpoint. The number is the group gain.", 15, muted)
    text(32, 132, "Training group", 16, weight=700)
    values = [abs(v) for row in groups.values() for c in controls
              for v in row["paired"][c]["per_seed_pct"]]
    bound = int(max(5, max(values)))+1
    for col, (c, title, color) in enumerate(zip(controls, ("Repeated anchor", "Repeated first support"),
                                               colors, strict=True)):
        x0 = 357 + col*408
        text(x0, 132, title, 17, color, 700, "middle")
        for tick in (-bound, 0, bound):
            x = x0 + 125*tick/bound
            text(x, 162, f"{tick}%", 13, muted, anchor="middle")
            line(x, 177, x, 452, "#7694a6" if tick == 0 else "#d5e1e9")
        for i, (label, row) in enumerate(zip(labels, groups.values(), strict=True)):
            y = 199+46*i
            if not col:
                text(32, y+5, label, 15, weight=600)
            record = row["paired"][c]
            vals = record["per_seed_pct"]
            line(x0-125, y, x0+125, y)
            for j, v in enumerate(vals):
                x = x0+125*v/bound
                z = y+7*(j-(len(vals)-1)/2)
                svg.append(f'<circle cx="{x:.2f}" cy="{z}" r="3.5" fill="{color}"/>')
            text(x0+227, y+5, f'{record["percent"]:+.2f}%', 15, color, 700, "end")
    line(32, 473, 993, 473)
    text(32, 503, "Gain is the percentage reduction in mean anchor point error relative to each control.", 14, muted)
    text(32, 529, "The screen requires at least 5% over the repeated anchor in every seed, plus the support and uncertainty checks.", 14, muted)
    return "\n".join(svg+["</svg>"])+"\n"


if __name__ == "__main__":
    print(plot(json.loads(Path(sys.argv[1]).read_text())), end="")
