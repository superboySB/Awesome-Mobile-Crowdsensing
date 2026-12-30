"""On-device IMPALA. One fixed-length rollout per update, with lagged behavior weights."""

import csv
import time
from pathlib import Path

import jax
import jax.numpy as j
import numpy as np
import optax

from mcs.train import digest, save, write_json

from . import model
from .env import ACTIONS, AGENTS, T

H = 20


def logp(logits, action):
    return j.take_along_axis(jax.nn.log_softmax(logits), action[..., None], -1)[..., 0]


def vtrace(r, values, discount, log_ratio):
    rho = j.exp(j.clip(log_ratio, -12, 12))
    clipped = j.minimum(rho, 1.0)
    delta = clipped * (r + discount * values[1:] - values[:-1])

    def backward(tail, items):
        diff, c = items
        y = diff + discount * c * tail
        return y, y

    target = (
        values[:-1] + jax.lax.scan(backward, j.zeros_like(values[0]), (delta, clipped), reverse=True)[1]
    )
    tail = j.concatenate((target[1:], values[-1:]), axis=0)
    advantage = (0.99 * clipped + 0.01 * rho) * (r + discount * tail - values[:-1])
    return jax.lax.stop_gradient((target, advantage))


def build(w, args):
    batch = args.batch
    actor, aux, target = model.init(w, args.seed, args.deadline)
    opt = optax.chain(
        optax.clip_by_global_norm(0.5),
        optax.adam(optax.cosine_decay_schedule(args.lr, args.updates, alpha=0.2), eps=1e-5),
    )
    aux_opt = optax.adam(0.00035)

    def reset(key):
        return w.reset(key, args.jitter), model.memory(), j.zeros((T, AGENTS, 2))

    reset_batch = jax.vmap(reset)
    initial = (
        actor,
        actor,
        aux,
        opt.init(actor),
        aux_opt.init(aux),
        reset_batch(jax.random.split(jax.random.key(args.seed + 1), batch)),
    )

    def rollout(behavior, carry, key):
        noise = jax.random.gumbel(key, (H, AGENTS, ACTIONS))

        def tick(carry, z):
            s, mem, positions = carry
            inputs = model.observe(w, s, args.deadline)
            logits, _, new_mem = model.policy(behavior, inputs, mem)
            action = j.argmax(logits + z, -1)
            nxt, reward, _ = w.step(s, action, inputs[2])
            dist = ((nxt.pos[:, None] - positions.reshape(T * AGENTS, 2)) ** 2).sum(-1)
            previous = j.arange(T * AGENTS) < AGENTS * s.t
            neg, _ = jax.lax.top_k(j.where(previous, -dist, -1e10), 10)
            novelty = j.where(s.t >= 5, j.sqrt(-neg).mean(-1) / 400, 0.0)
            positions = positions.at[s.t].set(nxt.pos)
            return (nxt, new_mem, positions), (inputs, mem, action, logp(logits, action), reward, novelty)

        carry, tape = jax.lax.scan(tick, carry, noise)
        return carry, tape, model.observe(w, carry[0], args.deadline)

    def loss(actor, inputs, memory, action, old, reward, bootstrap):
        logits, value, _ = model.policy(actor, inputs, memory)
        observed = logp(logits, action)
        values = j.concatenate((value, bootstrap[None]), axis=0)
        target_value, adv = vtrace(reward, values, 0.99, observed - old)
        adv = (adv - adv.mean()) / (adv.std() + 1.0e-5)
        entropy = -(jax.nn.softmax(logits) * jax.nn.log_softmax(logits)).sum(-1).mean()
        critic = 0.5 * j.square((target_value - value) / 20).mean()
        total = critic - (observed * adv).mean() - 0.01 * entropy
        return total, j.array([entropy, critic, (old - observed).mean()])

    @jax.jit
    def update(state, key, i):
        actor, behavior, aux, opt_state, aux_state, carry = state
        k0, k1 = jax.random.split(key)
        carry = jax.lax.cond(
            i % (T // H) == 0, lambda: reset_batch(jax.random.split(k0, batch)), lambda: carry
        )
        carry, tape, final = jax.vmap(rollout, (None, 0, 0), out_axes=(0, 1, 0))(
            behavior, carry, jax.random.split(k1, batch)
        )
        inputs, memory, action, old, r, novelty = tape

        def objective(p):
            error, coef, prob = model.auxiliary(p, target, inputs[0])
            return error, (coef, prob)

        (err, (coef, prob)), g = jax.value_and_grad(objective, has_aux=True)(aux)
        dp, aux_state = aux_opt.update(g, aux_state)
        aux = optax.apply_updates(aux, dp)
        intrinsic = args.intrinsic * (novelty + prob) * coef
        if args.deadline:
            intrinsic *= 1.0 - 0.85 * i / args.updates
        reward = j.clip(r + intrinsic, -1, 1)
        _, last, _ = model.policy(actor, final, carry[1])
        bootstrap = j.where((i + 1) % (T // H) == 0, 0.0, last)
        (objective, info), grad = jax.value_and_grad(loss, has_aux=True)(
            actor, inputs, memory, action, old, reward, bootstrap
        )
        dp, opt_state = opt.update(grad, opt_state)
        new_actor = optax.apply_updates(actor, dp)
        state = (new_actor, actor, aux, opt_state, aux_state, carry)
        return state, j.concatenate((info, j.array([objective, err, r.mean(), intrinsic.mean()])))

    return initial, update


def evaluate(w, method="trained", trace=False):
    def run(params, key, jitter):
        init, draw = jax.random.split(key)
        start = w.reset(init, jitter)
        noise = jax.random.gumbel(draw, (T, AGENTS, ACTIONS))

        def tick(carry, z):
            s, mem = carry
            deadline = params is not None and params["choice"][1].shape[0] > model.FEATURES
            inputs = model.observe(w, s, deadline)
            mask = inputs[2]
            if method in ("trained", "no-memory"):
                if method == "no-memory":
                    mem = model.memory()
                logits, _, mem = model.policy(params, inputs, mem)
                a = j.argmax(logits + z, -1)
            elif method == "greedy":
                # Maximize immediate local service using visible queues.
                score = inputs[1][..., 1] + inputs[1][..., 2]
                a = j.argmax(j.where(mask, score + 0.001 * z, -j.inf), -1)
            elif method == "patrol":
                # Sweep when queues are empty, slow down for fresh local data,
                # and avoid duplicating the coverage of visible teammates.
                f = inputs[1]
                score = (
                    0.45 * f[..., 0]
                    + 0.55 * f[..., 1]
                    + f[..., 2]
                    - 1.4 * f[..., 3]
                    + 1.8 * f[..., 4]
                    + 0.65 * f[..., 5]
                )
                a = j.argmax(j.where(mask, score + 0.3 * z, -j.inf), -1)
            elif method == "random":
                a = j.argmax(j.where(mask, z, -j.inf), -1)
            else:
                a = j.zeros(AGENTS, j.int32)
            nxt, _, (area, bad, _, idx, num) = w.step(s, a, mask)
            record = (nxt.pos, nxt.energy, nxt.last, idx, num) if trace else None
            return (nxt, mem), (area, bad, record)

        (end, _), (area, bad, tape) = jax.lax.scan(tick, (start, model.memory()), noise)
        stats = w.summarize(end, area.sum(0), bad.sum(0))
        return (stats, (start, tape)) if trace else stats

    return run


def keys(seed, count):
    return jax.vmap(lambda i: jax.random.fold_in(jax.random.key(seed), i))(j.arange(count))


def train(w, args):
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    write_json(out / "config.json", vars(args))
    state, update = build(w, args)
    batch_eval = jax.vmap(evaluate(w), (None, 0, None))

    @jax.jit
    def validate(actor):
        return jax.tree.map(j.mean, batch_eval(actor, keys(3021, args.validation), args.jitter))

    key = jax.random.key(args.seed + 2)
    best = float("inf")
    t0 = time.perf_counter()
    print("Training", args.city, jax.devices()[0].device_kind, flush=True)
    update.lower(state, key, j.array(0)).compile()
    validate.lower(state[0]).compile()
    compile_s = time.perf_counter() - t0
    print("Compile", round(compile_s, 1), "s", flush=True)
    t0 = time.perf_counter()
    with (out / "curve.csv").open("w") as f:
        last = np.zeros(7)
        for i in range(args.updates + 1):
            if i:
                state, last = update(state, jax.random.fold_in(key, i), i - 1)
            if i % args.every == 0 or i == args.updates:
                val = {k: float(v) for k, v in validate(state[0]).items()}
                info = dict(
                    zip(
                        ("entropy", "critic", "kl", "loss", "aux", "reward", "intrinsic"),
                        map(float, np.asarray(last)),
                        strict=True,
                    )
                )
                elapsed = time.perf_counter() - t0
                row = dict(update=i, steps=i * args.batch * H, elapsed=elapsed, **val, **info)
                if not np.isfinite(list(row.values())).all():
                    raise FloatingPointError(row)
                if i == 0:
                    writer = csv.DictWriter(f, fieldnames=row, lineterminator="\n")
                    writer.writeheader()
                writer.writerow(row)
                f.flush()
                score = val["weighted_bar"]
                if score < best:
                    save(out / "best.npz", state[0], step=i, score=score)
                    best = score
                print(
                    f"{i:5} {elapsed:6.1f}s | bar {score:.2f} | AoI {val['aoi']:.2f} | violation {val['violation']:.1%} | collect {val['collect']:.1%} | entropy {info['entropy']:.2f} | best {best:.2f}",
                    flush=True,
                )
    save(out / "final.npz", state[0], step=args.updates)
    write_json(
        out / "timing.json",
        {
            "device": jax.devices()[0].device_kind,
            "jax": jax.__version__,
            "compile_s": compile_s,
            "steps": row["steps"],
            "seconds": elapsed,
            "sha256": digest(out / "best.npz"),
        },
    )
