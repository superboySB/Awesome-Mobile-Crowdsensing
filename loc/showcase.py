"""Daily test roll-forward, retaining only coarse aggregate demand and ranking counts."""

import json
import sys
from datetime import date
from pathlib import Path

import jax
import numpy as np

from mcs import atlas
from mcs.verify import MODEL, write

from .__main__ import data, restore, scores
from .data import BOUNDS
from .model import rank


def coarse(cells):
    # Coarsen the 64x64 cells to 8x8 blocks before serializing any result.
    block = cells // 512 * 8 + cells % 64 // 8
    return np.bincount(block, minlength=64).reshape(8, 8).tolist()


def record():
    p = restore(MODEL)
    batch, centers, freq = data(2, True)

    @jax.jit
    def predict(x):
        regions = rank(p, x[:-2], centers, freq)[2]
        return (
            regions.argmax(-1),
            scores(p, x, centers, freq, "full"),
            scores(p, x, centers, freq, "frequent"),
        )

    n = len(batch[-1])
    chunks = [predict(tuple(t[np.arange(i, i + 128) % n] for t in batch)) for i in range(0, n, 128)]
    pred, model, frequent = jax.tree.map(lambda *x: np.concatenate(x)[:n], *chunks)
    dates = np.asarray(batch[-3])
    labels = np.asarray(batch[-1])
    # Merge the partial final day (six queries) into the previous one.
    days = np.minimum(dates, np.max(dates) - 1)
    frames = []
    for day in np.unique(days):
        take = days == day
        stats = {}
        for k, x in [("model", model), ("frequency", frequent)]:
            a = x[take]
            stats[k] = {
                "first": int(a[:, 0].sum()),
                "five": int(a[:, 1].sum()),
                "ten": int(a[:, 2].sum()),
                "reciprocal": float(a[:, 3].astype(float).sum()),
                "covered": int(a[:, 4].sum()),
            }
        frames.append(
            dict(
                begin=str(date.fromordinal(int(dates[take].min()))),
                end=str(date.fromordinal(int(dates[take].max()))),
                n=int(take.sum()),
                predicted=coarse(pred[take]),
                observed=coarse(labels[take]),
                area_first=int(model[take, 5].sum()),
                area_five=int(model[take, 6].sum()),
                **stats,
            )
        )
    return frames


def validate(d):
    np.testing.assert_array_equal(d["bounds"], BOUNDS)
    assert d["grid_origin"] == "north-west" and atlas.covers("stockholm", d["bounds"])
    assert d["basemap_sha256"] == atlas.MAPS["stockholm"]["sha256"]
    rows = d["frames"]
    assert sum(f["n"] for f in rows) == 15576
    for i, f in enumerate(rows):
        assert f["n"] >= 50
        if i:
            assert rows[i - 1]["end"] < f["begin"]
        for key in ("predicted", "observed"):
            a = np.asarray(f[key])
            assert a.shape == (8, 8) and a.sum() == f["n"] and np.min(a) >= 0
        for key in ("model", "frequency"):
            r = f[key]
            assert 0 <= r["first"] <= r["five"] <= r["ten"] <= r["covered"] <= f["n"]
            assert r["first"] <= r["reciprocal"] <= r["covered"]
    expected = json.loads(MODEL.with_name("results.json").read_text())
    for k, method in [("model", "full"), ("frequency", "frequent")]:
        mrr = sum(f[k]["reciprocal"] for f in rows) / 15576
        np.testing.assert_allclose(mrr, expected[method]["mrr"], atol=1.0e-6)


def backdrop():
    return '<defs><g id="stockholm">' + atlas.svg_image("stockholm", BOUNDS, 0, 0, 320, 320) + "</g></defs>"


def preview(frames):
    total = sum(f["n"] for f in frames)
    area = sum(f["area_first"] for f in frames) / total
    place = sum(f["model"]["first"] for f in frames) / total
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1120 541" fill="#142e48" font-family="sans-serif">',
        '<rect width="1120" height="541" fill="#f4f8fc"/>',
        backdrop(),
        '<text x="28" y="34" font-size="14" font-weight="bold" fill="#216180">t-LOCPRED　 /　 STOCKHOLM　 ·　 GOWALLA</text>',
        f'<text x="28" y="73" font-size="27" font-weight="bold">First stops across {total:,} test queries</text>',
        f'<text x="1090" y="73" font-size="17" text-anchor="end">Top 1　·　area {area:.2%}　/　place {place:.2%}</text>',
    ]
    grids = [np.sum([f[k] for f in frames], axis=0) for k in ("observed", "predicted")]
    maximum = max(g.max() for g in grids)
    for i, (label, grid) in enumerate(
        zip(("Observed first stops", "Predicted top areas"), grids, strict=True)
    ):
        parts.extend(
            [
                f'<g transform="translate({28 + 347 * i} 133)">',
                f'<text y="-16" font-size="18" font-weight="bold">{label}</text>',
                '<use href="#stockholm" opacity=".74"/>',
            ]
        )
        for y, x in np.ndindex(8, 8):
            value = grid[y, x]
            opacity = 0.93 * (np.log1p(value) / np.log1p(maximum)) ** 2
            parts.append(
                f'<rect x="{40 * x}" y="{40 * y}" width="40" height="40" fill="#154787" '
                f'fill-opacity="{opacity:.3f}" stroke="#0f3159" stroke-opacity=".35" stroke-width=".6"/>'
            )
            if value:
                fill, halo = ("white", "#143655") if opacity > 0.5 else ("#122e48", "white")
                parts.append(
                    f'<text x="{40 * x + 20}" y="{40 * y + 24}" font-size="12" font-weight="bold" text-anchor="middle" '
                    f'fill="{fill}" stroke="{halo}" stroke-width="2" paint-order="stroke">{value}</text>'
                )
        parts.append("</g>")
    parts.append(
        '<text x="728" y="117" font-size="18" font-weight="bold">Next place · mean reciprocal rank</text>'
    )
    for y in (0.15, 0.25, 0.35):
        h = 454 - 780 * y
        parts.append(
            f'<path d="M770 {h}H1087" stroke="#c6d5e5"/>'
            f'<text x="728" y="{h + 4}" fill="#556f83" font-size="13">{y}</text>'
        )
    for i, (key, label, color) in enumerate(
        [("model", "Calendar attention", "#164988"), ("frequency", "Visit frequency", "#b45120")]
    ):
        points = " ".join(
            f"{770 + 316 * t / (len(frames) - 1):.1f},{454 - 780 * f[key]['reciprocal'] / f['n']:.1f}"
            for t, f in enumerate(frames)
        )
        mrr = sum(f[key]["reciprocal"] for f in frames) / total
        parts.append(
            f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="3"/>'
            f'<text x="728" y="{409 + 32 * i}" font-size="17" fill="{color}">■ {label}　{mrr:.4f}</text>'
        )
    parts.extend(
        [
            '<text x="768" y="370" font-size="13">Oct 1</text><text x="1010" y="370" font-size="13">Oct 22–23</text>',
            '<text x="28" y="485" font-size="15">8 × 8 aggregate counts　·　64 × 64 area evaluation　·　North up　·　1–23 October 2010</text>',
            f'<text x="28" y="517" font-size="14" fill="#506980">{atlas.CREDIT}</text></svg>',
        ]
    )
    return "".join(parts)


if __name__ == "__main__":
    rows = record()
    cfg = json.loads(MODEL.with_name("config.json").read_text())
    with np.load(MODEL, allow_pickle=False) as a:
        selected = int(a["step"])
    page = Path(__file__).with_name("demand.html").read_text(encoding="utf-8")
    write(
        Path(sys.argv[1]),
        "t-LocPred + first-visit calendar attention",
        cfg["seed"],
        rows,
        page.replace("__MAP__", backdrop()).replace("__CREDIT__", atlas.CREDIT),
        preview(rows),
        selected=selected,
        queries=sum(f["n"] for f in rows),
        timezone="Europe/Stockholm",
        bounds=BOUNDS,
        grid_origin="north-west",
        basemap_sha256=atlas.MAPS["stockholm"]["sha256"],
    )
