"""Paired frozen-policy tests of the original, bandwidth-sharing and exclusive relays."""

import argparse
import csv
import json
from pathlib import Path

import jax
import numpy as np

from mcs.train import digest, load, write_json

from . import maps, ppo, world
from .__main__ import NAMES

ORIGINAL, SHIFTED, PAIRS = 9832, 9833, 128
FIELDS = (*NAMES, "same_car_slots", "over_three_direct_slots", "over_budget_slots")


def check_energy(m, positions, nodes, energy):
    """Recompute the cost on the host from traversed edges and UAV displacements."""
    air = positions[:, :, :2].astype(float)
    start = np.broadcast_to(np.asarray(m.bounds) / 2, air[:, :1].shape)
    flights = np.linalg.norm(np.diff(air, axis=1, prepend=start), axis=-1)
    origin = np.full_like(nodes[:, :1], int(m.center))
    previous = np.concatenate((origin, nodes[:, :-1]), axis=1)
    edge = np.asarray(m.dest)[previous] == nodes[..., None]
    if not (edge.sum(-1) == 1).all():
        raise ValueError("Unreachable or ambiguous car action")
    road = np.asarray(m.length)[previous, edge.argmax(-1)]
    np.testing.assert_allclose(positions[:, :, 2:], np.asarray(m.nodes)[nodes])
    v = np.concatenate((flights, road), axis=-1) / 10
    a = 0.5 * (v / 4.03) ** 2
    watts = (
        79.8563 * (1 + 3 * (v / 120) ** 2)
        + 88.6279 * np.sqrt(np.sqrt(1 + a**2) - a)
        + 0.5 * 0.6 * 1.225 * 0.05 * 0.503 * v**3
    )
    spent = (10 * watts.sum(1) / np.asarray(world.BUDGET)).mean(-1)
    np.testing.assert_allclose(spent, energy, rtol=3e-6)


def measurements(m, stats, tape, initial, mode):
    """Check 100 transitions per trial, then reduce the diagnostics by episode."""
    positions, (relay, agents, ids, payload), remaining, received, nodes = tape
    check_energy(m, positions, nodes, stats[:, 3])
    before = np.concatenate((initial[:, None], remaining[:, :-1]), axis=1)
    sent = np.zeros_like(before)
    credited = np.zeros_like(received)
    b, t, _ = np.indices(ids.shape)
    np.add.at(sent, (b, t, ids), payload)
    np.add.at(credited, (b, t, agents), payload)
    np.testing.assert_allclose(before - remaining, sent, atol=3e-4, rtol=2e-6)
    np.testing.assert_allclose(received, credited, atol=5e-4, rtol=2e-6)
    ratio = sent.sum((1, 2)) / initial.sum(-1)
    np.testing.assert_allclose(ratio, stats[:, 0], atol=2e-6)
    air = credited[:, :, :2].sum((1, 2)) / initial.sum(-1)
    np.testing.assert_allclose(air, stats[:, 5], atol=2e-6)
    shared = relay[..., 0] == relay[..., 1]
    width = np.where(shared & (mode == "shared"), 10, 20)
    allocations = np.stack([(relay == car).sum(-1) * 3 * width for car in (0, 1)], axis=-1)
    oversubscribed = allocations.max(-1) > 60
    direct = np.stack([((agents == car) & (payload > 0)).sum(-1) for car in (2, 3)], axis=-1)
    excess = direct.max(-1) > 3
    if mode != "legacy" and oversubscribed.any():
        raise ValueError("Assigned more than three 20 MHz channels to a car")
    if mode == "exclusive" and (shared.any() or excess.any()):
        raise ValueError("Exclusive association violated")
    values = np.column_stack((stats, shared.sum(1), excess.sum(1), oversubscribed.sum(1)))
    if not np.isfinite(values).all():
        raise ValueError("Non-finite deployment metrics")
    case = {
        "relay": relay[0, 0].tolist(),
        "assigned_mhz_by_car": allocations[0, 0].tolist(),
        "direct_links": [
            [int(a), int(p), float(x)]
            for a, p, x in zip(agents[0, 0], ids[0, 0], payload[0, 0], strict=True)
            if a >= 2 and x > 0
        ],
    }
    return values, case


def paired(scores):
    """Each row is one common initial load. Report within-sample uncertainty only."""
    baseline = scores["legacy"]
    if len(baseline) < 2:
        raise ValueError("At least two paired trials required")
    result = {}
    for mode in world.RELAY_MODES:
        x = scores[mode]
        if x.shape != baseline.shape or x.shape[1] != len(FIELDS):
            raise ValueError("Unpaired episode data")
        delta = x - baseline
        summary = {"mean": dict(zip(FIELDS, x.mean(0).tolist(), strict=True))}
        if mode != "legacy":
            se = delta.std(0, ddof=1) / np.sqrt(len(delta))
            summary.update(
                delta=dict(zip(FIELDS, delta.mean(0).tolist(), strict=True)),
                paired_se=dict(zip(FIELDS, se.tolist(), strict=True)),
                efficiency_wins=int((delta[:, NAMES.index("efficiency")] > 0).sum()),
            )
        result[mode] = summary
    return result


def report(city, moving, folder, out):
    checkpoint = folder / "best.npz"
    cfg = json.loads((folder / "config.json").read_text())
    if cfg["city"] != city or digest(checkpoint) != cfg["sha256"]:
        raise ValueError("Wrong city or checkpoint digest")
    p = load(checkpoint, ppo.init(0))
    m = maps.read(city, moving, cfg["actions"])
    keys = jax.random.split(jax.random.key(SHIFTED), PAIRS)
    starts = jax.vmap(lambda k: world.reset(m, jax.random.split(k)[0], True).initial)(keys)
    fixed = world.reset(m, jax.random.key(ORIGINAL), False).initial
    out.mkdir(parents=True, exist_ok=False)
    results = {
        "city": city,
        "moving": moving,
        "actions": cfg["actions"],
        "checkpoint": str(checkpoint),
        "sha256": cfg["sha256"],
        "device": jax.default_backend(),
        "jax": jax.__version__,
        "original_seed": ORIGINAL,
        "shifted_seed": SHIFTED,
        "pairs": PAIRS,
        "original": {},
    }
    samples = {}
    for mode in world.RELAY_MODES:

        def run(net, key, shifted=True, mode=mode):
            return ppo.execute(
                m, net, key, "policy", shifted=shifted, trace=True, events=True, relay_mode=mode
            )

        single = jax.jit(lambda net: run(net, jax.random.key(ORIGINAL), False))(p)
        stats, tape = jax.tree.map(lambda x: np.asarray(x)[None], single)
        original, case = measurements(m, stats, tape, np.asarray(fixed)[None], mode)
        results["original"][mode] = dict(zip(FIELDS, original[0].tolist(), strict=True), step1=case)
        batch = jax.jit(jax.vmap(run, (None, 0)))(p, keys)
        stats, tape = jax.device_get(batch)
        samples[mode], _ = measurements(m, stats, tape, np.asarray(starts), mode)
        print(city, moving, mode, "efficiency", samples[mode][:, 4].mean(), flush=True)
    results["shifted"] = paired(samples)
    with (out / "episodes.csv").open("w") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(("mode", "trial", *FIELDS))
        for mode, values in samples.items():
            writer.writerows((mode, i, *row) for i, row in enumerate(values))
    results["episodes_sha256"] = digest(out / "episodes.csv")
    write_json(out / "results.json", results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--city", choices=maps.AREA, default="NCSU")
    parser.add_argument("--moving", action="store_true")
    parser.add_argument("--model", type=Path, help="Directory with config.json and best.npz")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report(args.city, args.moving, args.model or Path("experiments/hi") / args.city / "gain", args.out)
