"""Plot the predeclared scoring budgets against one fixed evaluation target."""

import argparse
import json
from pathlib import Path


def figure(summary: dict) -> str:
    curves = summary["curves"]
    sizes = ("1", "2", "4", "8", "16")
    colors = {"trajectory": "#2b589a", "cosine": "#007869"}
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 900 480" width="900" height="480">',
           '<title>Rank agreement by number of scoring schedules</title>',
           '<rect width="900" height="480" fill="#fcfcfa"/>',
           '<g font-family="DejaVu Sans, sans-serif" fill="#142f40">']

    def text(x, y, content, size=14, weight=400, anchor="start", color="#142f40"):
        svg.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" '
                   f'text-anchor="{anchor}" fill="{color}">{content}</text>')

    text(34, 40, "Does averaging training orders improve attribution?", 23, 700)
    text(34, 70, "Mean per-query Spearman agreement against losses averaged over 16 independent evaluation orders.", 14)
    points = [v for series in curves.values() for row in series.values() for v in row["blocks"]]
    low, high = min(-.1, (min(points)*10//1)/10), max(.5, (max(points)*10//1+1)/10)

    def y(v):
        return 365 - 260*(v-low)/(high-low)

    for i in range(round(low*10), round(high*10)+1):
        height = y(i/10)
        stroke = "#abb6bd" if i == 0 else "#dee4e7"
        svg.append(f'<path d="M86 {height:.2f}h588" stroke="{stroke}"/>')
        text(73, height+5, f"{i/10:.1f}", 13, anchor="end")
    for i, n in enumerate(sizes):
        text(114+i*132, 391, n, 14, 600, "middle")
    text(378, 417, "Scoring orders per ensemble", 14, 600, "middle")
    for name, offset, title in (("trajectory", -8, "Trajectory"), ("cosine", 8, "Gradient cosine")):
        line = []
        color = colors[name]
        for i, n in enumerate(sizes):
            row = curves[name][n]
            x = 114+i*132+offset
            line.append(f'{x},{y(row["mean"]):.2f}')
            for v in row["blocks"]:
                svg.append(f'<circle cx="{x}" cy="{y(v):.2f}" r="4" fill="{color}" opacity=".32"/>')
            svg.append(f'<circle cx="{x}" cy="{y(row["mean"]):.2f}" r="5" fill="{color}"/>')
        svg.append(f'<polyline points="{" ".join(line)}" fill="none" stroke="{color}" stroke-width="2.8"/>')
        pos = 138 if name == "trajectory" else 239
        text(694, pos, title, 16, 700, color=color)
        text(694, pos+30, f'{curves[name]["16"]["mean"]:.3f} at 16', 17, 600, color=color)
    text(34, 457, "Faint dots show disjoint scoring groups. Lines show group means. Each group size uses the same 16 orders.", 14)
    return "\n".join([*svg, "</g></svg>"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("summary", type=Path)
    args = parser.parse_args()
    print(figure(json.loads(args.summary.read_text())))
