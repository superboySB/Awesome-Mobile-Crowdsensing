"""A fully recorded KAIST 3-D transfer trial and its untrained frontier baseline."""

import sys
from pathlib import Path

import jax
import numpy as np

from mcs import atlas
from mcs.data import load_scene
from mcs.episode import paired_keys
from mcs.verify import MODEL, write

from . import report, rollout, scene, view

SEED = 345678


def record():
    cfg, _, p, meta = report.restore(MODEL.parent)
    game = scene.Scene(cfg)
    key = paired_keys(SEED, 1)
    rows = [{"step": i, "seconds": i * scene.DT} for i in range(scene.HORIZON + 1)]
    scores = {}
    for label, method in [("terrain", "policy"), ("frontier", "frontier")]:
        result, (initial, steps, a) = jax.device_get(
            rollout.evaluator(game, meta["heads"], method, True)(p, key)
        )
        scores[label] = {k: float(v[0]) for k, v in result.items()}
        s = jax.tree.map(lambda u, v: np.concatenate((u, v[:, 0])), initial, steps)
        amount = s.offered - s.remaining
        for i, row in enumerate(rows):
            fair = amount[i].sum() ** 2 / max((amount[i] ** 2).sum() * cfg.points, 1e-6)
            row[label] = {
                "pos": s.pos[i].tolist(),
                "battery": s.battery[i].tolist(),
                "remaining": s.remaining[i].tolist(),
                "action": a[i - 1, 0].tolist() if i else [],
                "collection": float(amount[i].sum() / s.offered[i].sum()),
                "fairness": float(fair),
                "dropped": float(s.dropped[i]),
            }
    return game, rows, scores, meta


def validate(d):
    rows = d["frames"]
    assert len(rows) == scene.HORIZON + 1
    wall = np.array(d["wall"])
    for method in ("terrain", "frontier"):
        positions = np.array([r[method]["pos"] for r in rows])
        moves = scene.MOVES[np.array([r[method]["action"] for r in rows[1:]])]
        np.testing.assert_array_equal(np.diff(positions, axis=0), moves)
        assert (positions[..., 2] >= wall[positions[..., 0], positions[..., 1]]).all()
        amounts = np.array([r[method]["remaining"] for r in rows])
        assert np.diff(amounts, axis=0).max() < 1.0e-5
        battery = np.array([r[method]["battery"] for r in rows])
        assert np.diff(battery, axis=0).max() <= 0
        got = amounts[0] - amounts[-1]
        efficiency = got.sum() ** 3 / len(got) / np.square(got).sum() / (battery[0] - battery[-1]).sum()
        np.testing.assert_allclose(efficiency, d["scores"][method]["efficiency"], rtol=5e-6)


def preview(wall, poi, frames, scores):
    lines = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1120 528" fill="#e8f6ff" font-family="sans-serif"><rect width="1120" height="528" fill="#101f32"/>',
        '<text x="28" y="41" font-size="24" font-weight="bold">KAIST    /    Three UAVs above a synthetic disaster zone</text>',
        '<text x="28" y="69" font-size="15" fill="#a8bfd6">TEST 0000     ·     96 sources     ·     4 altitudes     ·     80 decisions     ·     15 s per step</text>',
    ]
    image = atlas.svg_image("kaist", load_scene("kaist", "static", 1).bounds, 0, 0, 12, 12)
    lines.append(f'<defs><g id="campus">{image}</g></defs>')
    lines.append(f'<text x="1098" y="517" font-size="12" text-anchor="end">{atlas.CREDIT}</text>')
    for i, (name, display) in enumerate(
        [("terrain", "Multi-layout IMPALA"), ("frontier", "Frontier baseline")]
    ):
        score = scores[name]
        lines.append(f'<text x="{30 + i * 550}" y="110" font-size="19">{display}</text>')
        lines.append(
            f'<text x="{30 + i * 550}" y="491" font-size="18">{score["collection"]:.1%} collected     ·     {score["efficiency"]:.2f} weighted Mb/kJ</text>'
        )

        def xy(x, y, h=0, offset=i):
            return f"{281 + offset * 550 + 20 * (x + y - 12):.1f},{163 + 12 * (x + 12 - y) - 19 * h:.1f}"

        def poly(points, fill):
            lines.append(
                f'<polygon points="{" ".join(points)}" fill="{fill}" stroke="#45627e" stroke-width="1"/>'
            )

        poly([xy(0, 0), xy(0, 12), xy(12, 12), xy(12, 0)], "#203953")
        lines.append(f'<use href="#campus" transform="matrix(20 12 -20 12 {281 + i * 550} 163)"/>')
        for x, y in sorted(np.argwhere(np.array(wall) > 0), key=lambda p: p[0] - p[1]):
            h = wall[x][y]
            square = [(x, y), (x + 1, y), (x + 1, y + 1), (x, y + 1)]
            bottom = [xy(*q) for q in square]
            top = [xy(*q, h) for q in square]
            for n in (0, 1):
                poly(
                    [bottom[n], bottom[n + 1], top[n + 1], top[n]],
                    "#304e68" if n == 1 else "#39586f",
                )
            poly(top, "#678098")
        for j, (x, y) in enumerate(poi):
            xx, yy = xy(x, y).split(",")
            color = "#fb7d68" if frames[-1][name]["remaining"][j] > 0.01 else "#718fa5"
            lines.append(f'<circle cx="{xx}" cy="{yy}" r="2.7" fill="{color}"/>')
        for a, color in enumerate(["#008875", "#dc6200", "#2158bf"]):
            path = [xy(*(np.array(row[name]["pos"][a]) + [0.5, 0.5, 1])) for row in frames]
            xx, yy = path[-1].split(",")
            lines.append(
                f'<polyline points="{" ".join(path)}" fill="none" stroke="{color}" stroke-width="2.25"/>'
            )
            lines.append(
                f'<circle r="5.5" fill="{color}" stroke="#10263a"><animate attributeName="cx" values="{";".join(p.split(",")[0] for p in path)}" dur="12s" repeatCount="indefinite"/><animate attributeName="cy" values="{";".join(p.split(",")[1] for p in path)}" dur="12s" repeatCount="indefinite"/></circle>'
            )
    return "".join(lines) + "</svg>"


def main(out):
    game, frames, scores, meta = record()
    base = load_scene("kaist", "static", 1)
    road = base.nodes[base.edges[base.edges[:, 0] < base.edges[:, 1]]] / base.extent * scene.GRID
    poi = (np.asarray(game.points) / base.extent * scene.GRID).round(4).tolist()
    wall = np.asarray(game.wall).tolist()
    page = view.HTML.replace("__PAYLOAD__", "__TRACE__").replace('value="7"', 'value="0"')
    page = page.replace(
        "const runs=Object.entries(data.runs)",
        """const runs=[['多地形 IMPALA','terrain'],['Frontier','frontier']].map(([name,key])=>{
        const xs=data.frames.map(f=>f[key]);
        const run={};
        for (const k of ['pos','battery','fairness','collection'])run[k]=xs.map(x=>x[k]);
        run.fraction=xs.map(x=>x.remaining.map((v,i)=>255*v/xs[0].remaining[i]));
        return [name,run]
    })""",
    )
    write(
        out,
        "Multi-layout IMPALA + MHRA + RER",
        SEED,
        frames,
        page,
        preview(wall, poi, frames, scores),
        scores=scores,
        trial=0,
        selected=meta["selected"],
        training_seed=meta["seed"],
        terrain_seed=game.c.terrain_seed,
        wall=wall,
        poi=poi,
        roads=road.round(3).tolist(),
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]))
