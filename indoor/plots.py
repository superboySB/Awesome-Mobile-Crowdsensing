"""A standalone two-floor replay, and validation curves suitable for Markdown."""

import csv
import json

import jax
import numpy as np

from . import scene
from .report import SEED


def training(path, source):
    if not source.exists():
        return
    with source.open() as stream:
        rows = list(csv.DictReader(stream))
    steps = int(rows[-1]["steps"])
    selected = np.argmax([float(row["score"]) for row in rows])
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1040 328" fill="#e5f2fd" font-size="13" font-family="sans-serif">',
        '<rect width="1040" height="328" fill="#111f32"/>',
        '<text x="25" y="36" font-size="22" font-weight="600">F3 + F4   /   Periodic survey</text>',
        f'<text x="1015" y="36" text-anchor="end" fill="#aabfd4">Validation  ·  {steps:,} team steps  ·  selected update {rows[selected]["update"]}</text>',
    ]
    for i, (name, title, color) in enumerate(
        [
            ("collected", "Fingerprint collection", "#54e2be"),
            ("violation", "Missed inspections", "#ffb35e"),
            ("repeat", "Covered in both periods", "#8fb6ff"),
        ]
    ):
        x0 = 24 + 338 * i
        values = np.array([float(row[name]) for row in rows])
        x = np.array([float(row["steps"]) * 300 / steps + x0 for row in rows])
        low = np.floor(values.min() * 10.0) / 10
        high = max(low + 0.1, np.ceil(values.max() * 10.0) / 10)
        y = 270 - 142 * (values - low) / (high - low)
        svg.append(
            f'<text x="{x0}" y="78" font-size="15">{title}</text><text x="{x0 + 300}" y="78" text-anchor="end" fill="{color}" font-size="16">{values[selected]:.2%}</text>'
        )
        for t in (0, 0.5, 1.0):
            yy = 270 - 142 * t
            svg.append(
                f'<path d="M{x0} {yy}h300" stroke="#3a4d63"/><text x="{x0}" y="{yy - 6}" fill="#aabfd4">{low + (high - low) * t:.0%}</text>'
            )
        line = " ".join(f"{a:.2f},{b:.2f}" for a, b in zip(x, y))
        svg.append(
            f'<polyline points="{line}" stroke="{color}" stroke-width="2.5" fill="none"/><circle r="4" cx="{x[selected]}" cy="{y[selected]}" fill="white"/>'
        )
        svg.append(
            f'<text x="{x0}" y="300">0</text><text x="{x0 + 300}" y="300" text-anchor="end">{steps / 1e6:g}M steps</text>'
        )
    path.write_text("".join(svg) + "</svg>")


def draw(path, w, traces, source):
    training(path / "training.svg", source)
    # Recorded noise keys use the same split as deploy() at trial index zero.
    key = jax.random.split(jax.random.fold_in(jax.random.key(SEED), 0))[0]
    first = w.reset(key).initial
    payload = scene.geometry(w, [first.tolist(), w.init.tolist()])
    payload.update(frames=scene.timeline(w.start, traces), seed=SEED, trial=0)
    (path / "replay.html").write_text(
        scene.player(payload).replace("__TRACE__", json.dumps(payload, separators=(",", ":")))
    )
