"""Joint ConvAOI, location-addressable memory, and next-place ranker."""

import jax
import jax.numpy as j

from .data import LENGTH, N


def init(seed, calendar=False):
    keys = iter(jax.random.split(jax.random.key(seed), 24))

    def w(*shape):
        return jax.nn.initializers.glorot_uniform()(next(keys), shape)

    p = {
        "encode": w(384, 24),
        "conv": w(3, 3, 48, 96),
        "decode": w(24, 64),
        "period": w(6, 64),
        "area_bias": j.zeros(4096),
        "repeat": j.array(1.0),
        "periodic": j.array(1.0),
        "time": w(24, 12),
        "poi": w(N + 2, 16),
        "address": w(4096, 12),
        "lstm": w(72, 128),
        "erase": w(72, 32),
        "write": w(72, 32),
        "key": w(44, 32),
        "time_att": w(12, 12),
        "fuse": w(108, 48),
        "global_head": w(48, N),
        "place_bias": j.zeros(N),
        "pointer": w(48, 32),
        "weights": j.array([0.3, 0.3, 0.4, 0.1, 1.0, 1.0, 1.0]),
    }
    if calendar:
        p["calendar"] = j.array([0.4, 0.2, 0.6, 0.3, 0.1, 0.0])
        p["calendar_area"] = j.array(0.6)
    return p


def calendar_features(firsts, ordinal, hour):
    _, _, times, dates = firsts.transpose(2, 0, 1)
    lag = ordinal[:, None] - dates
    same_day = lag % 7 == 0
    weekend = ((dates - 1) % 7 >= 5) == ((ordinal[:, None] - 1) % 7 >= 5)
    dt = j.abs(times - hour[:, None])
    daily = j.exp(-j.minimum(dt, 24 - dt) / 2.0)
    return j.stack((j.ones_like(dt), weekend, same_day, daily, j.exp(-lag / 4.0), daily * weekend), -1)


def conv_aoi(p, days, hour):
    # Space-to-depth (8 x 8 blocks) preserves individual cells in a 64 x 64 raster.
    b = len(days)
    ix = j.arange(b)[:, None, None]
    slot = j.arange(7)[None, :, None]
    x = (
        j.zeros((b, 7, 4096 * 6))
        .at[ix, slot, j.maximum(days, 0)]
        .add((days >= 0).astype(j.float32))
        .reshape(b, 7, 4096, 6)
    )
    repeat = x.sum((1, 3))
    periodic = x.sum(1)[j.arange(b), :, hour // 4]
    block = x.reshape(b, 7, 8, 8, 8, 8, 6).transpose(1, 0, 2, 4, 3, 5, 6).reshape(7, b, 8, 8, 384)
    block = j.tanh(block @ p["encode"])

    def update(carry, v):
        h, c = carry
        raw = jax.lax.conv_general_dilated(
            j.concatenate((v, h), -1),
            p["conv"],
            (1, 1),
            "SAME",
            dimension_numbers=("NHWC", "HWIO", "NHWC"),
        )
        i, f, g, o = j.split(raw, 4, -1)
        c = jax.nn.sigmoid(f + 1) * c + jax.nn.sigmoid(i) * j.tanh(g)
        return (jax.nn.sigmoid(o) * j.tanh(c), c), None

    h = j.zeros((b, 8, 8, 24))
    (h, _), _ = jax.lax.scan(update, (h, h), block)
    logits = h @ p["decode"] + p["period"][hour // 4, None, None]
    logits = logits.reshape(b, 8, 8, 8, 8).transpose(0, 1, 3, 2, 4).reshape(b, 4096)
    return logits + p["area_bias"] + p["repeat"] * j.log1p(repeat) + p["periodic"] * j.log1p(periodic)


def memory(p, hist, size, hour, use_memory):
    b = len(hist)
    ids = j.minimum(hist[:, :, 0], N + 1)
    addresses = hist[:, :, 1]
    times = p["time"][hist[:, :, 2]]
    valid = j.arange(LENGTH)[None] >= LENGTH - size[:, None]
    seq = j.concatenate((p["poi"][ids], p["address"][addresses], times), -1)
    # A sparse table with one slot per distinct visited cell, addressed by first occurrence.
    match = addresses[:, :, None] == addresses[:, None, :]
    slot = j.argmax(match & valid[:, None, :], -1)
    ix = j.arange(b)

    def update(carry, item):
        h, c, table = carry
        x, ok, addr = item
        cat = j.concatenate((h, x), -1)
        i, f, o, z = j.split(cat @ p["lstm"], 4, -1)
        nxt_c = c * jax.nn.sigmoid(f + 1) + jax.nn.sigmoid(i) * j.tanh(z)
        c = j.where(ok[:, None], nxt_c, c)
        h = j.where(ok[:, None], j.tanh(c) * jax.nn.sigmoid(o), h)
        if use_memory:
            old = table[ix, addr]
            written = old * (1 - jax.nn.sigmoid(cat @ p["erase"])) + j.tanh(cat @ p["write"])
            table = table.at[ix, addr].set(j.where(ok[:, None], written, old))
        return (h, c, table), h

    zero = j.zeros((b, 32))
    state = (zero, zero, j.zeros((b, LENGTH, 32)))
    (h, _, table), outputs = jax.lax.scan(update, state, (seq.swapaxes(0, 1), valid.T, slot.T))
    query = p["time"][hour]
    weights = (times * (query @ p["time_att"])[:, None, :]).sum(-1)
    alpha = jax.nn.softmax(j.where(valid, weights, -1e6))
    context = j.einsum("bt,tbd->bd", alpha, outputs)
    occupied = (slot == j.arange(LENGTH)) & valid
    read_key = j.tanh(j.concatenate((h, query), -1) @ p["key"])
    read = jax.nn.softmax(j.where(occupied, (table * read_key[:, None]).sum(-1), -1e6))
    mem = j.einsum("bt,btd->bd", read, table)
    vector = j.tanh(j.concatenate((h, query, context, mem), -1) @ p["fuse"])
    pointer = ((vector @ p["pointer"])[:, None] * outputs.swapaxes(0, 1)).sum(-1)
    return vector, pointer, weights, valid


def rank(p, samples, centers, freq, mode="full"):
    hist, size, days, hour, *side = samples
    b = len(hist)
    ids = hist[:, :, 0]
    # Only the prefix is used. OOV tokens are local equality keys, never trainable IDs.
    slots = j.arange(LENGTH)
    mask = slots >= LENGTH - size[:, None]
    duplicate = (ids[:, :, None] == ids[:, None, :]) & (slots[None, None, :] > slots[None, :, None])
    extra = (ids > N) & mask & ~duplicate.any(-1)
    allow = j.concatenate((j.ones((b, N), bool), extra), 1)
    candidate = j.concatenate((j.broadcast_to(j.arange(1, N + 1), (b, N)), ids), -1)
    area = j.concatenate((j.broadcast_to(centers[1:], (b, N)), hist[:, :, 1]), -1)
    match = (candidate[:, :, None] == ids[:, None, :]) & mask[:, None, :]
    count = match.sum(-1)
    if mode == "frequent":
        return j.where(allow, count, -1), candidate, None
    if mode == "recent":
        return j.where(allow, (match * (slots + 1)).max(-1), -1), candidate, None
    vector, pointer, similarity, valid = memory(p, hist, size, hour, mode != "no-memory")
    regions = conv_aoi(p, days, hour)
    if "calendar" in p and mode != "no-calendar":
        firsts, ordinal = side
        features = calendar_features(firsts, ordinal, hour)
        emphasis = jax.nn.softplus(features @ p["calendar"])
        context = j.zeros_like(regions).at[j.arange(b)[:, None], firsts[..., 1]].add(emphasis)
        regions += p["calendar_area"] * j.log1p(context)
    prior = j.concatenate((j.broadcast_to(j.log1p(freq[1:]), (b, N)), j.zeros((b, LENGTH))), -1)
    learned = j.concatenate((vector @ p["global_head"] + p["place_bias"], j.zeros((b, LENGTH))), -1)
    a, beta, c, d, e, f, g = p["weights"]
    dt = j.minimum(j.abs(hist[:, :, 2] - hour[:, None]), 24 - j.abs(hist[:, :, 2] - hour[:, None]))
    copy = pointer + e * similarity - f * dt / 6 + g * (slots - LENGTH) / LENGTH
    weight = jax.nn.softmax(j.where(valid, copy, -1e6))
    repeated = (match * weight[:, None, :]).sum(-1)
    logits = learned + a * prior + beta * j.log1p(count) + c * j.log1p(50 * repeated)
    if "calendar" in p and mode != "no-calendar":
        overlap = candidate[:, :, None] == firsts[:, None, :, 0]
        logits += j.log1p((overlap * emphasis[:, None]).sum(-1))
    if mode != "no-area":
        logits += (0.3 + d) * j.take_along_axis(regions, area, axis=1)
    if mode == "closed":
        allow = allow.at[:, N:].set(False)
    return j.where(allow, logits, -1e6), candidate, regions
