"""Rolling 15-second SF forecasts from the selected adaptive attention weights."""

import base64
import io
import json
import sys
from pathlib import Path

import jax
import numpy as np
from PIL import Image

from mcs import atlas
from mcs.train import digest, load
from mcs.verify import MODEL, write

from .__main__ import split
from .model import forecast, frames, initial


def record():
    settings = json.loads(MODEL.with_name("config.json").read_text())
    if digest(MODEL) != settings["sha256"]:
        raise ValueError("Network digest mismatch")
    params = load(MODEL, initial(settings["seed"], True))
    x = frames("sf")
    _, _, test = split(x)
    hist = test[:, :4]
    predict = jax.jit(lambda p, inputs, prior: forecast(p, inputs, True, prior))
    raw, att = jax.device_get(predict(params, hist, x[:72].mean(0)))
    series = []
    for i, y in enumerate(test[:, 4:]):
        row = {
            "slot": 101 + i,
            "history": [97 + i, 100 + i],
            "last": hist[i, -1].astype(int).tolist(),
            "truth": y[0].astype(int).tolist(),
            "prediction": np.round(raw[i, 0].astype(float), 6).tolist(),
            "attention": att[i].tolist(),
            "rmse": np.sqrt(((raw[i] - y) ** 2).mean((1, 2, 3))).tolist(),
            "persistence": np.sqrt(((hist[i, -1] - y) ** 2).mean((1, 2, 3))).tolist(),
        }
        series.append(row)
    with np.load(MODEL, allow_pickle=False) as weights:
        selected = int(weights["step"])
    return series, settings["seed"], selected


def validate(d):
    np.testing.assert_array_equal(d["bounds"], BOUNDS)
    assert d["grid_origin"] == "north-west" and atlas.covers("sf", d["bounds"])
    assert d["basemap_sha256"] == atlas.MAPS["sf"]["sha256"]
    assert len(d["frames"]) == 16
    for i, row in enumerate(d["frames"]):
        assert row["slot"] == 101 + i and row["history"] == [97 + i, 100 + i]
        target = np.array(row["truth"])
        assert target.shape == (32, 32, 2)
        assert target[..., 0].sum() == target[..., 1].sum()
        if i:
            np.testing.assert_array_equal(row["last"], d["frames"][i - 1]["truth"])
        for k, score in [("prediction", "rmse"), ("last", "persistence")]:
            value = np.sqrt(np.mean((np.asarray(row[k]) - target) ** 2))
            np.testing.assert_allclose(value, row[score][0], atol=1e-6)
        np.testing.assert_allclose(np.array(row["attention"]).sum(-1), 1, atol=1e-6)


# flows() writes each northing y to row 31-y. Display row zero at the north edge.
BOUNDS = ((-122.4620, 37.7441), (-122.3829, 37.8137))
WIDTH, HEIGHT = 320, 356


def backdrop(*, compact=False):
    image = atlas.svg_image("sf", BOUNDS, 0, 0, WIDTH, HEIGHT)
    if compact:
        # A thumbnail keeps the three views small enough for the repository page.
        original = atlas.data_uri("sf")
        with Image.open(io.BytesIO(base64.b64decode(original.split(",", 1)[1]))) as source:
            source.thumbnail((820, 820), Image.Resampling.LANCZOS)
            buf = io.BytesIO()
            source.save(buf, format="WEBP", quality=88)
        image = image.replace(original, "data:image/webp;base64," + base64.b64encode(buf.getvalue()).decode())
    return '<defs><g id="sf-map">' + image + "</g></defs>"


def preview(series):
    targets = np.array([f["truth"] for f in series])[..., 0].sum(0)
    estimates = np.array([f["prediction"] for f in series])[..., 0].sum(0)
    rmse = np.sqrt(np.square([f["rmse"] for f in series]).mean())
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1080 574" fill="#132f38" font-family="sans-serif">',
        '<rect width="1080" height="574" fill="#f6f9f7"/>',
        backdrop(compact=True),
        '<text x="28" y="31" fill="#057665" font-size="14" font-weight="bold">ATTCONVLSTM　/　SAN FRANCISCO　·　32 × 32</text>',
        '<text x="28" y="68" font-size="26" font-weight="bold">Arrivals across 16 consecutive forecasts</text>',
        f'<text x="1050" y="68" font-size="17" text-anchor="end">5-step RMSE　{rmse:.5f}</text>',
    ]
    for k, (title, grid) in enumerate(
        [("Observed", targets), ("Predicted", estimates), ("Predicted − observed", estimates - targets)]
    ):
        x0 = 28 + 352 * k
        parts.extend(
            [
                f'<g transform="translate({x0} 122)">',
                f'<text y="-14" font-size="17" font-weight="bold">{title}</text>',
                f'<text x="320" y="-14" text-anchor="end" font-size="15">Σ {grid.sum():,.1f}</text>',
                '<use href="#sf-map"/>',
                '<rect width="320" height="356" fill="#ffffff" opacity="0.18"/>',
            ]
        )
        for y, x in np.ndindex(32, 32):
            v = grid[y, x]
            tone = ("#cd4e1c" if v > 0 else "#1659b2") if k == 2 else "#006454"
            opacity = 0.91 * min(1, abs(v) / (6 if k == 2 else 24)) ** 0.6
            parts.append(
                f'<rect x="{10*x}" y="{HEIGHT*y/32:g}" width="10" height="{HEIGHT/32:g}" '
                f'fill="{tone}" fill-opacity="{opacity:.3f}" stroke="#132f38" stroke-opacity=".11" stroke-width=".4"/>'
            )
        parts.append("</g>")
    parts.extend(
        [
            '<text x="28" y="515" font-size="15">Slots 101–116　·　15 seconds per step　·　North up</text>',
            '<text x="551" y="515" fill="#006454" font-size="15">■ Inflow</text>',
            '<text x="675" y="515" fill="#bb4316" font-size="15">■ Overprediction</text>',
            '<text x="864" y="515" fill="#1659b2" font-size="15">■ Underprediction</text>',
            f'<text x="28" y="550" fill="#49656b" font-size="14">{atlas.CREDIT}</text></svg>',
        ]
    )
    return "".join(parts)


if __name__ == "__main__":
    sequence, seed, selected = record()
    page = Path(__file__).with_name("forecast.html").read_text(encoding="utf-8")
    write(
        Path(sys.argv[1]),
        "Adaptive AttConvLSTM",
        seed,
        sequence,
        page.replace("__MAP__", backdrop()).replace("__CREDIT__", atlas.CREDIT),
        preview(sequence),
        selected=selected,
        city="sf",
        horizon=5,
        stride_seconds=15,
        bounds=BOUNDS,
        grid_origin="north-west",
        basemap_sha256=atlas.MAPS["sf"]["sha256"],
    )
