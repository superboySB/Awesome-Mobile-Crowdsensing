"""Deterministic replay of one measured episode from the published policy."""

import itertools

import jax
import numpy as np

from mcs.player import encode
from mcs.train import load

from . import campus, maps, ppo, world
from .__main__ import NAMES
from .view import episode, road_network, wgs84

BRANCH = "jax-hi-madrl"
ALGORITHM = "h-CoPO + i-EOI · team efficiency"
CHECKPOINT = "experiments/hi/NCSU/gain/best.npz"
SEED, STEPS = 9832, world.STEPS


def record():
    city = "NCSU"
    m = maps.read(city)
    road = road_network(city)
    params = load(CHECKPOINT, ppo.init(0))
    key = jax.random.key(SEED)
    start = world.reset(m, key, False)
    metrics, tape = jax.device_get(
        jax.jit(lambda p: ppo.execute(m, p, key, "policy", shifted=False, trace=True, events=True))(params)
    )
    pos, (relay, agent, pid, success), bits, volume, nodes = tape
    return episode(
        city,
        m,
        road,
        start,
        pos,
        relay,
        nodes,
        bits,
        volume,
        (agent, pid, success),
        dict(zip(NAMES, metrics.tolist(), strict=True)),
    )


def audit(data):
    frames = data["frames"]
    city = data["city"]
    west, south, east, north = maps.AREA[city][:4]
    if data["geo"]["bounds"] != [[west, south], [east, north]]:
        raise ValueError("Wrong geographic bounds")
    if data["geo"]["points_lonlat"] != wgs84(city, data["points"]):
        raise ValueError("Unregistered sites")
    for frame in frames:
        if frame["lonlat"] != wgs84(city, frame["pos"]):
            raise ValueError("Endpoint coordinates differ")
        if frame["routes_lonlat"] != [wgs84(city, path) for path in frame["paths"]]:
            raise ValueError("Car road coordinates differ")
    for old, new in itertools.pairwise(frames):
        np.testing.assert_allclose(sum(old["load"]) - sum(new["load"]), sum(new["sent"]), atol=0.015)
        sent = np.zeros(4)
        received = np.zeros(len(old["load"]))
        for a, b, v in new["links"]:
            sent[a] += v
            received[b] += v
        np.testing.assert_allclose(sent, new["sent"], atol=0.001)
        np.testing.assert_allclose(received, np.array(old["load"]) - new["load"], atol=0.001)
        for i, path in enumerate(new["paths"]):
            np.testing.assert_allclose(path[0], old["pos"][2 + i], atol=0.02)
            np.testing.assert_allclose(path[-1], new["pos"][2 + i], atol=0.02)
        if any(j not in (0, 1) for j in new["relay"]):
            raise ValueError("Invalid relay")
    np.testing.assert_allclose(frames[-1]["collection"], data["metrics"]["collection"], atol=1e-5)


def render(data):
    return {
        "trace.json": encode(data),
        "preview.svg": campus.preview(data),
        "replay.html": campus.page({"gain": data}, "legacy", published=True),
    }
