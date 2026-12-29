"""Render the validation histories directly from the released CSVs."""

import argparse
import csv
from pathlib import Path

import numpy as np


def curves(root, output):
    series = []
    for name, colour in (("mappo", "#037867"), ("mabptt", "#2557b5"), ("ippo", "#c4591f")):
        runs = []
        for path in sorted(root.glob(f"kaist/{name}/*/validation.csv")):
            with path.open() as stream:
                runs.append(
                    [
                        [float(r[k]) for k in ("team_steps", "aoi", "response", "delay")]
                        for r in csv.DictReader(stream)
                    ]
                )
        if len(runs) != 3:
            raise ValueError(f"Expected three seeds for {name}")
        series.append((name.upper().replace("MABPTT", "MA-BPTT"), colour, np.array(runs)))

    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1152 382" width="1152" height="382">',
        '<rect width="1152" height="382" fill="#fafbf9"/>',
        '<g font-family="DejaVu Sans,sans-serif" font-size="14" fill="#213844">',
        '<text x="26" y="33" font-size="18" font-weight="bold">KAIST  /  Validation</text>',
        '<text x="26" y="56" fill="#58707e">2 UAVs + 2 cars    ·    128 scenarios    ·    mean and range of 3 seeds</text>',
    ]
    for i, (name, colour, _) in enumerate(series):
        x = 735 + i * 132
        svg += [
            f'<path d="M{x} 37h25" stroke="{colour}" stroke-width="4"/>',
            f'<text x="{x + 32}" y="42">{name}</text>',
        ]
    for idx, (title, maximum, scale) in enumerate(
        [
            ("Mean age  /  slots", 12, 1),
            ("Calls answered  /  %", 100, 100),
            ("Wait incl. misses  /  slots", 60, 1),
        ]
    ):
        left = 54 + 378 * idx
        svg += [f'<text x="{left}" y="97" font-size="16" font-weight="bold">{title}</text>']
        for i in range(6):
            y = 308 - i * 38
            x = left + i * 61
            svg += [
                f'<path d="M{left} {y}h305" stroke="#d9e2e2"/>',
                f'<text x="{left - 10}" y="{y + 5}" text-anchor="end">{i * maximum / 5:g}</text>',
                f'<text x="{x}" y="331" text-anchor="middle">{i * 10:g}</text>',
            ]
        for _, colour, values in series:
            # Exclude untrained iteration zero to show differences after learning starts.
            x = left + 305 * (values[0, 1:, 0] / 1e6) / 50.0
            y = 308 - 190 * np.minimum(values[:, 1:, idx + 1] * scale / maximum, 1.0)

            def points(yy, xs=x):
                return " ".join(f"{a:.1f},{b:.1f}" for a, b in zip(xs, yy, strict=True))

            band = points(y.min(0)) + " " + points(y.max(0)[::-1], x[::-1])
            svg += [
                f'<polygon points="{band}" fill="{colour}" opacity=".11"/>',
                f'<polyline points="{points(y.mean(0))}" stroke="{colour}" fill="none" stroke-width="2.6"/>',
            ]
    svg.append('<text x="576" y="366" text-anchor="middle">Team steps (millions)</text></g></svg>')
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(svg) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("release"))
    p.add_argument("--out", type=Path, default=Path("runs/report/validation.svg"))
    args = p.parse_args()
    curves(args.root, args.out)
