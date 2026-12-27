"""Plot layout uncertainty and intact errors on a common scale."""

import json
import math
import sys
from pathlib import Path

from .reference_frozen import INPUTS
from .support_report import FAMILIES

LABELS = ("VGGT-Ω   416 px", "VGGT-Ω   64 → 416 px", "200 layouts", "2,000 layouts",
          "Random batches", "Balanced batches", "One texture", "Ten textures")


def plot(result: dict) -> str:
    rows = [result["groups"][name] for name in INPUTS+FAMILIES]
    cols = ("repeat", "redundant")
    ink, muted = "#162b41", "#47647a"
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="1080" height="610" '
           'viewBox="0 0 1080 610" font-family="DejaVu Sans, sans-serif">',
           '<title>Reduction in scale-aligned point error from distinct views</title>',
           '<rect width="1080" height="610" fill="#f9fbfd"/>',
           '<rect x="18" y="164" width="1044" height="88" rx="8" fill="#deeff2"/>']

    def text(x, y, label, size=15, color=ink, weight=400, anchor="start"):
        svg.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" '
                   f'fill="{color}" text-anchor="{anchor}">{label}</text>')

    def line(x, y, end, bottom, color="#d3dfe6", width=1):
        svg.append(f'<line x1="{x}" y1="{y}" x2="{end}" y2="{bottom}" '
                   f'stroke="{color}" stroke-width="{width}"/>')

    text(32, 44, "Do three distinct support views help reconstruct the anchor?", 26, weight=700)
    text(32, 79, "Dots show the drop in point error versus each control. Positive values favor distinct views.", 17, muted)
    text(32, 128, "Model and input", 16, weight=700)
    text(297, 128, "Intact error", 16, weight=700, anchor="middle")
    bounds = [v*1000 for row in rows for c in cols for v in row["paired"][c]["gain_ci"]]
    low = min(-1, math.floor(min(bounds)))
    high = max(1, math.ceil(max(bounds)))
    for j, c in enumerate(cols):
        left = 380+j*350
        title = ("Repeated anchor", "Repeated first support")[j]
        color = ("#007367", "#a94d18")[j]
        text(left+138, 115, title, 17, color, 700, "middle")

        def xpos(v):
            return round(left+272*(v-low)/(high-low), 2)

        for t in (low, 0, high):
            line(xpos(t), 162, xpos(t), 536, "#708c9a" if t == 0 else "#cddce5")
            text(xpos(t), 149, str(t), 13, muted, anchor="middle")
        for i, (row, label) in enumerate(zip(rows, LABELS, strict=True)):
            y = 187+43*i+(22 if i >= 2 else 0)
            if j == 0:
                text(32, y+5, label, 16, weight=700 if i < 2 else 400)
                text(297, y+5, f'{row["errors"]["intact"]["point"]*1000:.1f}', 16, anchor="middle")
            cell = row["paired"][c]
            a, b = (xpos(v*1000) for v in cell["gain_ci"])
            line(a, y, b, y, color, 3)
            for tip in (a, b):
                line(tip, y-5, tip, y+5, color, 1.5)
            svg.append(f'<circle cx="{xpos(cell["gain"]*1000)}" cy="{y}" r="5" fill="{color}"/>')
    text(32, 565, "All errors and gains are in thousandths of a training unit after fitting one scale per clip.", 15, muted)
    text(32, 589, "Bars show paired 95% bootstrap intervals over 16 layouts. Proxy rows average the saved seeds.", 15, muted)
    return "\n".join(svg+["</svg>"])+"\n"


if __name__ == "__main__":
    print(plot(json.loads(Path(sys.argv[1]).read_text())), end="")
