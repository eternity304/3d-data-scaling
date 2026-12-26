"""Draw opposing and reinforcing motion separately for each travel direction."""

import json
import sys
from pathlib import Path

LABELS = (("reproduction", "Reproduction · 416 px"), ("original", "Original · 512 px"),
          ("original_same_pixels", "Original · 416 px"))


def plot(result):
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="1060" height="670" '
           'viewBox="0 0 1060 670" font-family="DejaVu Sans, sans-serif">',
           '<title>Frozen VGGT-Ω translation-direction accuracy by travel and turn</title>',
           '<rect width="100%" height="100%" fill="#f8fafc"/>']
    ink, muted, green, red = "#142c43", "#455e73", "#006e61", "#ad451c"

    def text(x, y, label, size=14, color=ink, weight=400, anchor="start"):
        svg.append(f'<text x="{x}" y="{y}" fill="{color}" font-size="{size}" '
                   f'font-weight="{weight}" text-anchor="{anchor}">{label}</text>')

    def rect(x, y, width, height, color):
        svg.append(f'<rect x="{x}" y="{y}" width="{width}" height="{height}" fill="{color}"/>')

    text(32, 44, "Does the direction error follow the turn or the combined motion?", 24, ink, 700)
    text(32, 74, "Translation direction within 15°   /   16 fresh layouts   /   384 pairs per bar", 16, muted)
    for x, color, label in ((32, green, "Opposing motion"), (250, red, "Reinforcing motion")):
        rect(x, 100, 14, 14, color)
        text(x+23, 113, label, 15, color, 700)
    for col, (sign, title) in enumerate(((-1, "Negative travel"), (1, "Positive travel"))):
        x = 283+col*386
        text(x, 159, title, 17, ink, 700)
        for i, (key, name) in enumerate(LABELS):
            y = 192+87*i
            if col == 0:
                text(32, y+19, name, 17, ink, 600)
            for j, (turn, color) in enumerate(((-sign, green), (sign, red))):
                row = result["models"][key]["groups"][f"travel{sign:+}_turn{turn:+}"]
                p = row["direction_pass"]/row["n"]
                h = y+26*j
                text(x, h+4, "Turn +" if turn > 0 else "Turn −", 13, muted)
                rect(x+58, h-10, 207, 17, "#dce5eb")
                rect(x+58, h-10, 207*p, 17, color)
                text(x+334, h+4, f"{100*p:.1f}%", 15, color, 700, "end")
    rect(32, 430, 996, 1, "#c4d3dd")
    text(32, 465, "Direction accuracy gap in percentage points", 18, ink, 700)
    text(32, 490, "Opposing minus reinforcing, averaged within layout. Brackets show paired 95% bootstrap intervals.", 14, muted)
    text(400, 523, "Full panel", 14, muted, 700)
    text(708, 523, "Depth control, matched pairs", 14, muted, 700)
    for i, (key, name) in enumerate(LABELS):
        y = 553+i*28
        text(32, y, name)
        model = result["models"][key]
        for x, item in ((400, model["gap"]), (708, model["matched"]["10"])):
            v = item["direction"]
            label = "No pairs" if v is None else (
                f'{100*v["mean"]:+.1f}   [{100*v["low"]:+.1f}, {100*v["high"]:+.1f}]')
            text(x, y, label, 15, ink, 600)
    pair = result["models"]["reproduction"]["matched"]["10"]
    text(32, 646, f'Depth control uses {pair["n"]} pairs from {pair["layouts"]} layouts, '
         'matched on visibility and displacement at both resolutions.', 14, muted)
    return "\n".join(svg+["</svg>"])


if __name__ == "__main__":
    print(plot(json.loads(Path(sys.argv[1]).read_text())))
