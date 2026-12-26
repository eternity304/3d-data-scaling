"""Draw paired contrasts and each intact camera setting from the offline report."""

import json
import math
import sys
from pathlib import Path


def plot(report):
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="700" '
           'viewBox="0 0 1000 700" font-family="DejaVu Sans, sans-serif">',
           '<title>Frozen VGGT-Ω rotation errors by motion and focal length</title>',
           '<rect width="100%" height="100%" fill="#f8fafc"/>']
    ink, muted, teal, rust = "#172e44", "#435a72", "#00695d", "#a83c1e"

    def text(x, y, value, size=15, color=ink, weight=400, anchor="start"):
        svg.append(f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}" '
                   f'fill="{color}" font-weight="{weight}">{value}</text>')

    def line(x, y, a, b, color="#cdd9e3", width=1):
        svg.append(f'<line x1="{x}" y1="{y}" x2="{a}" y2="{b}" '
                   f'stroke="{color}" stroke-width="{width}"/>')

    text(34, 44, "Which camera changes increase rotation error?", 26, ink, 700)
    text(34, 72, "Frozen VGGT-Ω   /   16 layouts   /   1,152 intact camera pairs   /   416 × 416 pixels", 16, muted)
    text(34, 116, "Mean change in rotation error", 18, ink, 700)
    text(965, 116, "Difference and 95% interval", 14, muted, anchor="end")
    rows = [("magnitude", "Large − small turn"), ("sign", "Positive − negative turn"),
            ("baseline", "Wide − narrow baseline"), ("lens", "Long − short focal length")]
    effects = report["intact"]["contrasts"]
    limit = max(1, math.ceil(max(abs(x) for key, _ in rows for x in effects[key]["rotation"].values())))

    def xpos(v):
        return 489+v*241/limit

    for i in range(-limit, limit+1):
        x = xpos(i)
        line(x, 137, x, 304, muted if i == 0 else "#d4dfe6")
        text(x, 324, f"{i}°", 13, muted, anchor="middle")
    for j, (key, label) in enumerate(rows):
        e = effects[key]["rotation"]
        y = 157+42*j
        color = teal if e["mean"] < 0 else rust
        text(34, y+5, label)
        line(xpos(e["low"]), y, xpos(e["high"]), y, color, 3)
        svg.append(f'<circle cx="{xpos(e["mean"])}" cy="{y}" r="5" fill="{color}"/>')
        text(965, y+5, f'{e["mean"]:+.2f}°  [{e["low"]:+.2f}, {e["high"]:+.2f}]',
             15, color, 600, "end")
    text(34, 366, "Mean rotation error within each setting", 18, ink, 700)
    text(965, 366, "Degrees   /   48 pairs per cell", 14, muted, anchor="end")
    cells = report["intact"]["cells"]
    top = max(x["rotation"] for x in cells) or 1
    for i, (f, name) in enumerate(((.85, "Short focal length"), (1.2, "Long focal length"))):
        offset = 34+i*477
        text(offset, 402, f"{name}   ·   {f:.2f} × image width", 15, muted, 600)
        text(offset, 433, "Turn (rad)", 14, muted)
        for col, (b, title) in enumerate(((0, "Zero"), (.16, "Narrow"), (.72, "Wide"))):
            x = offset+111+col*112
            text(x+54, 433, title, 14, muted, anchor="middle")
            for row, t in enumerate((-.145, -.035, .035, .145)):
                y = 445+row*39
                if not col:
                    text(offset, y+23, f"{t:+.3f}", 15)
                value = next(c["rotation"] for c in cells
                             if tuple(c["condition"]) == (b, abs(t), 1 if t > 0 else -1, f))
                intensity = value/top
                svg.append(f'<rect x="{x}" y="{y}" width="108" height="35" rx="3" '
                           f'fill="#14466d" fill-opacity="{.06+.94*intensity:.3f}"/>')
                text(x+54, y+23, f"{value:.2f}°", 15,
                     "white" if intensity > .53 else ink, 600, "middle")
    text(34, 641, "Each contrast changes one factor and averages over the others. Intervals resample whole layouts.", 14, muted)
    text(34, 667, "Baselines are 0, 0.16 and 0.72. Turn sign follows the camera path. Darker cells indicate larger errors.", 14, muted)
    return "\n".join(svg+["</svg>"])


if __name__ == "__main__":
    print(plot(json.loads(Path(sys.argv[1]).read_text())))
