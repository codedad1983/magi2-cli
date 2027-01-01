"""Build the tables and the plot from a saved evaluation. Uses the standard library only."""
import argparse
import csv
import json
import math
from pathlib import Path


def tables(data, folder):
    metrics = data["metrics"]
    fields = list(metrics["q2"])
    sequences = [k for k in fields if isinstance(data["series"]["q2"][k], list)]
    count = data["protocol"]["frames"]
    with (folder / "summary.csv").open("w", newline="", encoding="utf-8") as file:
        w = csv.writer(file, lineterminator="\n")
        w.writerow(["checkpoint", *fields])
        for q, row in metrics.items():
            w.writerow([q, *(row[k] for k in fields)])
    with (folder / "frames.csv").open("w", newline="", encoding="utf-8") as file:
        w = csv.writer(file, lineterminator="\n")
        w.writerow(["checkpoint", "frame", "start_s", *sequences])
        for q, series in data["series"].items():
            if any(len(series[k]) not in (count, count - 1) for k in sequences):
                raise ValueError("Incomplete frame sequence")
            for i in range(count):
                def score(values):
                    offset = count - len(values)
                    return values[i - offset] if i >= offset else ""
                w.writerow([q, i + 1, i / 12.5, *(score(series[k]) for k in sequences)])


def chart(data, folder):
    colors = {"q2": "#007399", "q3": "#b34e06", "q4": "#7245b8"}
    panels = [
        ("musiq_spaq_0_100", "512 × 281", "VBench resize"),
        ("musiq_native_0_100", "640 × 352", "Original size"),
    ]
    values = [v for k, _, _ in panels for q in colors for v in data["series"][q][k]]
    low, high = math.floor(min(values) / 10) * 10, math.ceil(max(values) / 10) * 10
    parts = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1060 665" role="img">',
             '<title>Technical image quality across 65 frames at two input sizes</title>',
             '<rect width="1060" height="665" rx="14" fill="#fafafa"/>',
             '<g font-family="Arial, Helvetica, sans-serif" fill="#171717">',
             '<text x="32" y="46" font-weight="bold" font-size="29">MUSIQ by frame</text>',
             '<text x="1026" y="44" text-anchor="end" font-size="17">MAGI-2 482B   /   Seed 45</text>']
    for panel, (metric, size, mode) in enumerate(panels):
        top = 119 + panel * 286
        def px(i):
            return 65 + i * 15
        def py(v):
            return top + (high - v) * 194 / (high - low)
        parts.append(f'<text x="32" y="{top-22}" font-size="19" font-weight="bold">{size} · {mode}</text>')
        for tick in range(low, high + 1, 10):
            y = py(tick)
            parts.append(f'<path d="M65 {y}H1025" stroke="#dedede"/>')
            parts.append(f'<text x="50" y="{y+5}" font-size="16" fill="#545454" text-anchor="end">{tick}</text>')
        for i in [0, 8, 16, 24, 32, 40, 48, 56, 64]:
            parts.append(f'<text x="{px(i)}" y="{top+218}" text-anchor="middle" fill="#545454" font-size="16">{i+1}</text>')
        for j, (q, color) in enumerate(colors.items()):
            score = data["metrics"][q][metric]
            x = 592 + j * 155
            parts.append(f'<circle cx="{x}" cy="{top-29}" r="6" fill="{color}"/>')
            parts.append(f'<text x="{x+14}" y="{top-22}" font-size="19" font-weight="bold" fill="{color}">{q.upper()}  {score:.2f}</text>')
            coords = " ".join(f"{px(i)},{py(v):.2f}" for i, v in enumerate(data["series"][q][metric]))
            parts.append(f'<polyline points="{coords}" fill="none" stroke="{color}" stroke-width="2.6" stroke-linejoin="round"/>')
    parts.append('<text x="545" y="651" text-anchor="middle" font-size="16">Frame number · 12.5 fps</text></g></svg>')
    (folder / "quality.svg").write_text("\n".join(parts) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("input", nargs="?", type=Path, default=Path("measured.json"))
    parser.add_argument("--out", type=Path, default=Path("."))
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    source = json.loads(args.input.read_text(encoding="utf-8"))
    tables(source, args.out)
    chart(source, args.out)
