"""Render the paired frozen Ω results with the same percentage scales in each panel."""

import json
import sys
from pathlib import Path


def plot(report: dict) -> str:
    width, height = 1050, 614
    ink, muted = "#142c40", "#475e70"
    series = (("intact", "#006d65"), ("swap", "#af421a"))
    svg = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
           f'viewBox="0 0 {width} {height}" font-family="DejaVu Sans, sans-serif">',
           '<title>Patch retrieval and direct camera estimates on paired synthetic views</title>',
           '<rect width="100%" height="100%" fill="#f8fafc"/>']

    def text(x, y, label, size=14, color=ink, weight=400, anchor="start"):
        svg.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" '
                   f'font-weight="{weight}" text-anchor="{anchor}">{label}</text>')

    def line(x1, y1, x2, y2, color, stroke=1):
        svg.append(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" '
                   f'stroke="{color}" stroke-width="{stroke}"/>')

    def panel(x, title, caption, rows):
        rows = list(rows)
        text(x, 109, title, 18, ink, 700)
        text(x, 133, caption, 13, muted)
        start, span = x+137, 205
        for pct in (0, 50, 100):
            xpos = start+span*pct/100
            text(xpos, 168, f"{pct}%", 12, muted, anchor="middle")
            line(xpos, 179, xpos, 185+len(rows)*34, "#ccd8e2")
        for i, (_, color) in enumerate(series):
            text(x+411+63*i, 168, ("Intact", "Swap")[i], 13, color, 700, "end")
        for j, (label, values) in enumerate(rows):
            y = 201+j*34
            text(x, y, label, 14)
            for i, (key, color) in enumerate(series):
                v = values[key]
                xpos = start+span*v["mean"]
                ypos = y-10+10*i
                line(start+span*v["low"], ypos, start+span*v["high"], ypos, color, 2)
                svg.append(f'<circle cx="{xpos}" cy="{ypos}" r="4" fill="{color}"/>')
                text(x+411+63*i, y, f'{v["mean"]*100:.1f}', 14, color, 600, "end")

    text(32, 41, "Frozen VGGT-Ω   /   What changes when support textures change?", 23, ink, 700)
    text(32, 68, "16 synthetic layouts   ·   80 four-view clips   ·   fixed geometry and anchor image", 15, muted)
    labels = ["RGB", "DINO"] + [f"{kind} {i}" for i in (4, 11, 17, 23) for kind in ("Frame", "Cross")]
    panel(32, "Correct patch at rank one", "Shift ≥52 pixels  ·  676 candidates per support view",
          ((label, report["far_top1"][label.replace(" ", "").lower()]) for label in labels))
    groups = report["camera"]
    rows = [("All mixed", groups["mixed"]["success"]),
            ("Narrow", groups["narrow"]["success"]),
            ("Wide", groups["wide"]["success"]),
            ("Pure rotation", groups["pure_rotation"]["success"])]
    panel(537, "Successful camera poses", "192 mixed-motion pairs  ·  48 pure rotations", rows)
    text(674, 367, "Success criteria", 15, ink, 700)
    text(674, 394, "Rotation error ≤2° in every condition.", 14)
    text(674, 419, "For mixed motion, translation direction", 14)
    text(674, 441, "must also be within 15° of ground truth.", 14)
    text(674, 482, "Narrow and wide refer to the two", 14, muted)
    text(674, 504, "nominal baselines, 0.16 and 0.72.", 14, muted)
    line(32, 543, 1011, 543, "#ccd8e2")
    text(32, 571, "Dots show means in percent. Lines show 95% bootstrap intervals across layouts, stratified by travel axis.", 14)
    text(32, 594, "Swap changes support textures only. The model predicts cameras directly from all four views.", 14, muted)
    return "\n".join(svg+["</svg>"])


if __name__ == "__main__":
    print(plot(json.loads(Path(sys.argv[1]).read_text())))
