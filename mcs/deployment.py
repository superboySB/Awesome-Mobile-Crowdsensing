"""Ex-ante vehicle placement and an optimistic reachability bound for KAIST roads."""

import numpy as np


def sites(nodes, extent, hops, count, radius, eligible=None, *, coverage=False):
    """Select distinct starts before any trajectory or request is revealed.

    Coordinate ascent on a uniform area grid. Each vehicle contributes its best
    service proximity, including the option to drive to another reachable node.
    """
    from scipy.spatial.distance import cdist

    if eligible is None:
        eligible = np.ones(len(nodes), bool)
    if count > np.count_nonzero(eligible):
        raise ValueError("More cars than available deployment sites")
    axis = (np.arange(40) + 0.5) / 40
    grid = np.stack(np.meshgrid(axis, axis), axis=-1).reshape(-1, 2) * extent
    d = cdist(nodes, grid)
    # Smooth proximity rewards near misses. A connected component adds reach
    # even if the car starts beyond relay range.
    direct = np.clip(1 - (d / radius) ** 2, 0, 1)
    reachable = np.isfinite(hops)
    reach = np.zeros_like(d)
    for ids in np.unique(reachable, axis=0):
        closest = np.min(d[ids], axis=0)
        reach[ids] = (closest <= radius) + 0.5 * np.clip(1 - (closest / radius) ** 2, 0, 1)
    quality = reach + 0.6 * direct + 0.4 * (d <= radius * 0.92)
    if coverage:
        # A large serviceable region beats redundant coverage near the depot.
        # Keep a safety margin for discrete flight actions at the edge.
        quality += 7 * (reach >= 1) + 2 * (reach >= 1.12)
    chosen = []
    for i in range(count * 8):
        slot = i % count
        others = chosen[:slot] + chosen[slot + 1 :]
        covered = quality[others].max(axis=0) if others else 0
        scores = np.maximum(0, quality - covered).sum(1)
        scores[~eligible] = -np.inf
        scores[others] = -np.inf
        best = int(scores.argmax())
        if slot == len(chosen):
            chosen.append(best)
        elif scores[best] > scores[chosen[slot]] + 1e-9:
            chosen[slot] = best
    return np.array(chosen, dtype=np.int32)


def bound(world, keys):
    """Fraction of calls that could be served ignoring time, energy and radio contention."""
    import jax
    from scipy.spatial import cKDTree

    if world.road_steps is None or not world.mixed or not world.e:
        raise ValueError("Needs mixed road teams, positive relay range and requests")
    from .episode import scenario

    state = jax.vmap(lambda k: scenario(world, k)[0])(keys)
    nodes = np.array(world.map.nodes)
    paths = np.asarray(world.road_steps)
    components, labels = np.unique(np.isfinite(paths), axis=0, return_inverse=True)
    limit = max(float(world.radius[-1]), float(world.radius[0]) + world.c.relay)
    valid = np.stack(
        [cKDTree(nodes[ids]).query(np.asarray(state.events))[0] <= limit for ids in components]
    )
    available = valid[labels[np.asarray(state.node)], np.arange(len(keys))[:, None]].any(axis=1)
    return {
        "components": len(components),
        "reachable": float(available.mean()),
        "any_start": float(valid.any(0).mean()),
    }


if __name__ == "__main__":
    import argparse
    import json
    from pathlib import Path

    from .episode import paired_keys
    from .train import write_json
    from .world import Config, World

    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    report = json.loads((args.folder / "summary.json").read_text())
    world = World(Config(**report["world"]))
    results = bound(world, paired_keys(report["seed"], report["count"]))
    if max(r["response"] for r in report["methods"].values()) > results["reachable"] + 1e-5:
        raise ValueError("A reported response violates the geometric bound")
    print(args.folder, results)
    write_json(args.folder / "reach.json", results)
