"""Draw both locked and sensitivity results directly from the archived tables."""

import json
import sys
from pathlib import Path


def plot(primary: dict, grid: dict) -> str:
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="940" height="500" '
           'viewBox="0 0 940 500" font-family="DejaVu Sans, sans-serif">',
           '<title>Pose success at different correspondence precision levels</title>',
           '<rect width="940" height="500" fill="#f6f9fc"/>']

    def text(x, y, label, size=14, weight=400, color="#17324c", anchor="start"):
        svg.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" '
                   f'fill="{color}" text-anchor="{anchor}">{label}</text>')

    text(32, 43, "How precisely must a match locate the same point?", 24, 700)
    text(32, 71, "768 mixed-motion camera pairs  /  32 layouts  /  pose success, including failed solves", 15)
    text(32, 118, "Target grid", 15, 700)
    for x, method, name, color in ((204, "pnp", "True anchor depth", "#00756b"),
                                    (571, "rays", "Image coordinates only", "#345ba0")):
        text(x, 118, name, 16, 700, color)
        for j, cell in enumerate((0, 1, 2, 4, 8)):
            y = 154+j*52
            if method == "pnp":
                text(32, y+4, "Exact" if cell == 0 else f"{cell} px", 15, 600)
            key = f"{method}_{cell}"
            accuracy = primary["primary"]["rows"][key]["success"]
            svg.append(f'<rect x="{x}" y="{y-12}" width="250" height="21" fill="#dfe7ee"/>')
            svg.append(f'<rect x="{x}" y="{y-12}" width="{250*accuracy:.3f}" height="21" fill="{color}"/>')
            if cell:
                value = grid["primary"]["rows"][key]["success"]
                svg.append(f'<circle cx="{x+250*value:.3f}" cy="{y-1}" r="5" stroke="#132235" '
                           'stroke-width="2" fill="#fff"/>')
            text(x+321, y+4, f"{100*accuracy:.1f}%", 14, 700, anchor="end")
    text(32, 414, "Bars show the original pixel grid. Open circles show rounding relative to each anchor.", 15)
    text(32, 444, "A successful pose is within 2° of the true rotation and 15° of the true translation direction.", 14)
    text(32, 470, "All targets come from ground truth. The two methods use the same visible points and calibration.", 14)
    return "\n".join(svg+["</svg>"])


if __name__ == "__main__":
    print(plot(*(json.loads(Path(name).read_text()) for name in sys.argv[1:])))
