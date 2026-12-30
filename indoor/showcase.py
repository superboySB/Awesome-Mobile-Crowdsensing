"""Recompute and validate all five vehicles' two-floor collection decisions."""

import json
import sys
from pathlib import Path

import jax
import jax.numpy as j
import numpy as np

from mcs.train import digest
from mcs.verify import MODEL, write

from .data import BRIDGES, SHAFTS
from .env import A, P, T, World
from .plots import PAGE
from .report import SEED, read
from .train import deploy

REFERENCE = Path("release/indoor/full/best.npz")


def record(w):
    keys = jax.vmap(lambda i: jax.random.fold_in(jax.random.key(SEED), i))(j.arange(16))
    first = w.reset(jax.random.split(keys[0])[0]).initial
    frames = [{"step": i, "period": 1 + int(i > P)} for i in range(T + 1)]
    summary = {}
    for name, path in [("trained", MODEL), ("reference", REFERENCE)]:
        if digest(path) != json.loads(path.with_name("timing.json").read_text())["sha256"]:
            raise ValueError("Wrong indoor checkpoint")
        p, prior = read(path)
        scores, (nodes, actions, sites, taken) = jax.device_get(
            deploy(w, "trained", prior, True)(p, keys, 5.0)
        )
        summary[name] = {k: float(v[0]) for k, v in scores.items()}
        frames[0][name] = {
            "node": [int(w.start)] * A,
            "actions": [],
            "take": [],
            "collected": 0,
            "rides": 0,
        }
        for t in range(T):
            events = [
                [int(a), int(sites[t, a, k]), int(taken[t, a, k])] for a, k in np.argwhere(taken[t] > 0)
            ]
            frames[t + 1][name] = {
                "node": nodes[t].tolist(),
                "actions": actions[t].tolist(),
                "take": events,
                "collected": frames[t][name]["collected"] + int(taken[t].sum()),
                "rides": frames[t][name]["rides"] + int(np.isin(actions[t], [25, 26]).sum()),
            }
    return frames, [first.tolist(), w.init.tolist()], summary


def validate(d):
    assert digest(REFERENCE) == d["comparison_sha256"]
    assert len(d["frames"]) == T + 1 and len(d["poi"]) == 390
    for name in ("trained", "reference"):
        collected = rides = 0
        for i, f in enumerate(d["frames"]):
            assert f["step"] == i and f["period"] == 1 + int(i > P)
            if i in (0, P + 1):
                demand = d["demand"][f["period"] - 1].copy()
            row = f[name]
            used = np.zeros(A)
            for agent, site, n in row["take"]:
                assert 0 < n <= demand[site]
                used[agent] += n
                demand[site] -= n
                collected += n
            assert max(used) <= 175
            rides += sum(a in (25, 26) for a in row["actions"])
            assert row["rides"] == rides and row["collected"] == collected
        np.testing.assert_allclose(
            d["summary"][name]["collected"], collected / np.sum(d["demand"]), rtol=1e-6
        )
        assert d["summary"][name]["rides"] == rides


def preview(w, frames, summary):
    colors = ["#ffb370", "#c798ff", "#f9dc6f", "#85bdfc", "#ff8aac"]
    nodes = np.asarray(w.nodes)
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1140 550" fill="#e6f4ff" font-family="sans-serif"><rect width="1140" height="550" fill="#0b182a"/>',
        '<text x="33" y="35" font-size="15" fill="#88deca">MADRL-PosVCS   /   SITE 02     ·     TWO FLOORS     ·     FIVE VEHICLES</text>',
        '<text x="33" y="78" font-size="29" font-weight="bold">First inspection period   /   125 moves</text>',
    ]
    seen = {k for row in frames[1 : P + 1] for _, k, _ in row["trained"]["take"]}
    for floor in range(2):

        def xy(pos, level=floor):
            return (44 + level * 558 + (pos[2] - 130) * 0.72, 140 + (pos[1] - 260) * 0.72)

        parts.append(
            f'<text x="{33 + floor * 558}" y="119" fill="#73e3c8" font-size="19">F{floor + 3}</text>'
        )
        for z, y, x in nodes:
            if z == floor:
                cx, cy = xy((z, y, x))
                parts.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="2" fill="#3f5874"/>')
        for i, pos in enumerate(w.poi.tolist()):
            if pos[0] == floor:
                x, y = xy(pos)
                parts.append(
                    f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3.7" fill="{"#32d6b6" if i in seen else "#f15147"}"/>'
                )
        for a, color in enumerate(colors):
            seq = [nodes[r["trained"]["node"][a]] for r in frames[: P + 1]]
            commands = []
            for k, pos in enumerate(seq):
                if pos[0] != floor:
                    continue
                action = "M" if k == 0 or seq[k - 1][0] != floor else "L"
                x, y = xy(pos)
                commands.append(f"{action}{x:.1f},{y:.1f}")
            if commands:
                parts.append(
                    f'<path d="{" ".join(commands)}" stroke="{color}" stroke-width="2" fill="none" opacity=".84"/>'
                )
    stats = summary["trained"]
    parts.append(
        f'<text x="33" y="527" font-size="17">Trial 0   ·   Period 1 collected {stats["first"]:.1%}   ·   Red dots mark unserved sites. Path colours identify vehicles.</text>'
    )
    return "".join(parts) + "</svg>"


def main(out):
    w = World()
    frames, demand, summary = record(w)
    page = PAGE.replace("__DATA__", "__TRACE__").replace('value="93"', 'value="0"')
    page = page.replace(
        "let x0=",
        """d.runs={};
    for (const k of ['trained','reference']){
       const rows=d.frames.map(f=>f[k]);
       d.runs[k]={at:rows.map(r=>r.node),actions:rows.slice(1).map(r=>r.actions),take:rows.map(r=>r.take)};
    }
    let x0=""",
    )
    page = page.replace("NOISY TRIAL 01", "NOISY TRIAL 00").replace(
        "Periodic fingerprint survey", "Fingerprint survey · lift-aware MAPPO"
    )
    page = page.replace(
        "Select a policy to rerun the same episode offline.",
        "Trained = lift-aware MAPPO. Reference = original MAPPO.",
    )
    with np.load(MODEL, allow_pickle=False) as a:
        selected = int(a["step"])
    write(
        out,
        "Lift-cost constrained MAPPO + VIME",
        SEED,
        frames,
        page,
        preview(w, frames, summary),
        nodes=w.nodes.tolist(),
        poi=w.poi.tolist(),
        demand=demand,
        bridges=BRIDGES,
        lifts=SHAFTS.tolist(),
        T=T,
        P=P,
        comparison_sha256=digest(REFERENCE),
        comparison=str(REFERENCE),
        summary=summary,
        selected=selected,
        training_seed=99,
        trial=0,
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]))
