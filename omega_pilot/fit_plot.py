"""Make a dependency-free figure from the archived memorization report."""

import json
import sys
from pathlib import Path


def plot(report: dict) -> str:
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="510" '
           'viewBox="0 0 1000 510" font-family="DejaVu Sans, sans-serif">',
           '<title>Camera recovery across updates and after changing the scene</title>',
           '<rect width="1000" height="510" fill="#f7fafc"/>']
    ink, slate = "#172f45", "#455a70"

    def text(x, y, label, size=14, color=ink, weight=400, anchor="start"):
        svg.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" '
                   f'font-weight="{weight}" text-anchor="{anchor}">{label}</text>')

    def rect(x, y, w, h, color):
        svg.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{color}"/>')

    text(32, 42, "Can the proxy recover both camera motions?", 25, weight=700)
    text(32, 72, "Joint success requires rotation error ≤2° and translation-direction error ≤15°. Each row shows one seed.", 15, slate)
    text(32, 118, "Width", 15, weight=700)
    text(105, 118, "Loss", 15, weight=700)
    text(197, 118, "Seed", 15, weight=700)
    text(285, 118, "Training pairs by update   /   48", 15, weight=700)
    text(650, 118, "Transfer at update 1,000", 15, weight=700)
    for j, step in enumerate(("0", "100", "500", "900", "1000")):
        text(312+65*j, 147, step, color=slate, anchor="middle")
    text(650, 147, "New texture / 48", color=slate)
    text(814, 147, "New layout / 384", color=slate)
    for i, (key, result) in enumerate(report.items()):
        width, objective = key.split("-")
        color = "#26599a" if objective == "joint" else "#007364"
        for j, (seed, row) in enumerate(result["seeds"].items()):
            y = 179+i*73+j*30
            if j == 0:
                rect(32, y-23, 926, 1, "#d2dfe8")
                text(32, y+15, width, 16, weight=700)
                text(105, y+15, objective.title(), 15, color, 600)
            text(197, y, seed, color=slate)
            for col, k in enumerate(("0", "100", "500", "900", "1000", "texture", "novel")):
                x = 285+65*col if col < 5 else 650+164*(col-5)
                n, total = row[k]["joint"], row[k]["pairs"]
                w = 54 if col < 5 else 128
                rect(x, y-16, w, 23, "#e5edf4")
                rect(x, y+4, w*n/total, 3, color)
                text(x+w/2, y, n, 14, ink, 600, "middle")
    rect(32, 450, 926, 1, "#c4d0dc")
    text(32, 480, "Counts refer to camera pairs. Bars show the fraction recovered within each column.", 14, slate)
    return "\n".join(svg+["</svg>"])+"\n"


if __name__ == "__main__":
    print(plot(json.loads(Path(sys.argv[1]).read_text())), end="")
