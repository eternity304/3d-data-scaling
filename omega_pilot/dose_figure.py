"""Two scales for the same paired rotation-error measurement."""

import json
import sys
from pathlib import Path

SERIES = (("courtyard", "Courtyard", "#b74a19"), ("office", "Office", "#7651aa"),
          ("pipes", "Pipes", "#1567b1"), ("dslr_mean", "Three-scene mean", "#172f43"),
          ("synthetic", "Synthetic", "#008270"))


def figure(summary: dict) -> str:
    rows = summary["random"]["paths"]
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="1060" height="565" viewBox="0 0 1060 565">',
           '<title>Rotation error changes over 32 actual AdamW steps at two rates</title>',
           '<rect width="1060" height="565" fill="#fcfbf8"/>',
           '<g font-family="DejaVu Sans, sans-serif" fill="#172f43">']

    def label(x, y, text, size=14, align="start", weight=400):
        svg.append(f'<text x="{x}" y="{y}" text-anchor="{align}" font-weight="{weight}" '
                   f'font-size="{size}">{text}</text>')

    label(34, 40, "Does a smaller step preserve real camera accuracy?", 24, weight=700)
    label(34, 68, "Change in mean pairwise rotation error from the pretrained head. Below zero is better.", 16)
    for x, (_, name, color) in zip([45, 232, 390, 540, 832], SERIES, strict=True):
        svg.append(f'<line x1="{x}" x2="{x+26}" y1="102" y2="102" stroke="{color}" stroke-width="4"/>')
        label(x+35, 107, name, 15)
    for left, rate, title, ticks, scale in (
        (90, "1.0", "Original rate (10⁻⁵)   ·   degrees", [-1, -.5, 0, .5, 1, 1.5], 1),
        (604, "0.01", "100× smaller (10⁻⁷)   ·   millidegrees", [-16, -12, -8, -4, 0, 4, 8, 12], 1000),
    ):
        label(left, 156, title, 17, weight=700)

        def y(value):
            return 446-260*(value-ticks[0])/(ticks[-1]-ticks[0])

        for tick in ticks:
            height = y(tick)
            color = "#728390" if tick == 0 else "#dae0e3"
            svg.append(f'<path d="M{left} {height}h395" stroke="{color}" stroke-width="1.2"/>')
            label(left-12, height+5, f"{tick:g}", 13, "end")
        steps = list(rows[rate])
        for j, step in enumerate(["0", *steps]):
            label(left+65*j, 471, step, align="middle")
        for key, _, color in SERIES:
            values = [0., *[rows[rate][step]["mean"][key]*scale for step in steps]]
            points = [(left+65*i, y(value)) for i, value in enumerate(values)]
            coords = " ".join(f"{x},{height:.2f}" for x, height in points)
            stroke = 3.5 if key == "dslr_mean" else 2
            svg.append(f'<polyline points="{coords}" fill="none" stroke="{color}" stroke-width="{stroke}"/>')
            for x, height in points[1:]:
                svg.append(f'<circle cx="{x}" cy="{height:.2f}" r="3.4" fill="{color}"/>')
        label(left+195, 496, "Optimizer step", 14, "middle")
    label(34, 538, "32 balanced random policies × 16 orders. Each panel uses a different vertical scale. One millidegree is 0.001°.", 14)
    return "\n".join([*svg, "</g></svg>"])


if __name__ == "__main__":
    print(figure(json.loads(Path(sys.argv[1]).read_text())))
