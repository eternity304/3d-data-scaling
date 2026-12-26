"""Render the archived trajectories as a dependency-free SVG figure."""

import json
import sys
from pathlib import Path

from .stage1_report import STATES


def plot(report: dict) -> str:
    elements = ['<svg xmlns="http://www.w3.org/2000/svg" width="960" height="645" '
                'viewBox="0 0 960 645" font-family="DejaVu Sans, sans-serif" fill="#1c2c43">',
                '<title>Frozen geometry diagnostics across training updates</title>',
                '<rect width="100%" height="100%" fill="#f7f9fc"/>']

    def label(x, y, words, size=13, anchor="start", weight=400):
        elements.append(f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}" '
                        f'font-weight="{weight}">{words}</text>')

    def line(x1, y1, x2, y2, color, width=1, dash="none"):
        elements.append(f'<path d="M{x1},{y1} L{x2},{y2}" stroke="{color}" '
                        f'stroke-width="{width}" stroke-dasharray="{dash}"/>')

    palette = {200: "#bd511d", 2000: "#007677"}
    label(31, 37, "What changes during pretraining?", 24, weight=700)
    label(31, 62, "32 held-out development layouts  /  1,024 clips  /  mean of two initializations", 14)
    for col, (size, color) in enumerate(palette.items()):
        x = 650 + col*141
        line(x, 33, x+24, 33, color, 4)
        label(x+32, 38, f"{size:,} scenes", 13)
    charts = [
        ("point", "3D point error", [0, .15, .30, .45, .60], None),
        ("angle", "Rotation error (degrees)", [0, 2, 4, 6, 8], report["stationary"]),
        ("travel_order", "Travel ordered correctly (%)", [30, 40, 50, 60, 70], 50),
        ("turn_order", "Turn ordered correctly (%)", [30, 40, 50, 60, 70], 50),
    ]
    for i, (metric, title, ticks, ref) in enumerate(charts):
        x0, y0 = 80+(i % 2)*467, 120+(i//2)*243
        label(x0, y0-14, title, 16, weight=700)
        scale = 100 if metric.endswith("_order") else 1
        series = {}
        for size in palette:
            series[size] = []
            for step in STATES:
                values = [r[metric]["mean"] for r in report["models"]
                          if r["mixed"] and r["size"] == size and r["step"] == step]
                series[size].append(scale*sum(values)/len(values))
        if any(p < ticks[0] or p > ticks[-1] for values in series.values() for p in values):
            raise ValueError(f"unexpected plot range for {metric}")

        def y(value):
            return round(y0+164*(ticks[-1]-value)/(ticks[-1]-ticks[0]), 2)

        for tick in ticks:
            line(x0, y(tick), x0+363, y(tick), "#d4dee8")
            label(x0-10, y(tick)+4, f"{tick:g}", anchor="end")
        if ref is not None:
            line(x0, y(ref), x0+363, y(ref), "#536379", 1.5, "5 4")
        for step in STATES:
            label(x0+step*.363, y0+184, step, 11, "middle")
        for size, color in palette.items():
            points = [(x0+step*.363, y(value)) for step, value in zip(STATES, series[size])]
            for left, right in zip(points, points[1:]):
                line(*left, *right, color, 2.7)
            for x, v in points:
                elements.append(f'<circle cx="{x}" cy="{v}" r="3.6" fill="{color}"/>')
    label(480, 583, "Training updates", 14, "middle", 700)
    line(40, 612, 70, 612, "#536379", 1.5, "5 4")
    label(80, 617, "Dashed lines show stationary-camera error and chance ordering. Lower errors and higher ordering are better.", 13)
    return "\n".join(elements+["</svg>"])


if __name__ == "__main__":
    print(plot(json.loads(Path(sys.argv[1]).read_text())))
