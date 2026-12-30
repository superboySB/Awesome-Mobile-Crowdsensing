"""On-device recurrent PPO. Each UID has separate actor and critic parameters."""

import csv
import time
from pathlib import Path

import jax
import jax.numpy as j
import numpy as np
import optax

from mcs.train import digest, save, write_json

from .env import A, T, preflight
from .model import compress, init, logprob, memory, policy
from .report import limit_local

SEQ = 5
SCALE = 10.0


def observe(w, s):
    image, loc = jax.vmap(w.observe)(s)
    return compress(image), loc


def rollout(w, p, key, batch, variation, flight_scale, preflight_cost=0.0, steer_loss=0.0):
    rng, noise = jax.random.split(key)
    start = jax.vmap(lambda k: w.reset(k, variation))(jax.random.split(rng, batch))
    eps = jax.random.normal(noise, (T // SEQ, SEQ, batch, A, 2))

    def step(carry, white):
        s, h, count = carry
        image, loc = jax.vmap(w.observe)(s)
        obs = compress(image), loc
        h, (mu, v) = policy(p, h, obs)
        action = mu + j.exp(j.tanh(p["logstd"])) * white
        cmd = action * flight_scale
        target = None
        if steer_loss:
            cmd, trimmed, _, _ = jax.vmap(lambda state, a, wall: limit_local(w, state, a, wall))(
                s, cmd, image[..., -1]
            )
        if preflight_cost or steer_loss:
            cmd, blocked = jax.vmap(lambda state, a: preflight(w, state, a))(s, cmd)
            count += blocked.sum(1)
        if steer_loss:
            target = jax.lax.stop_gradient((cmd / flight_scale, trimmed | blocked))
        nxt, reward, _ = jax.vmap(w.step)(s, cmd)
        if preflight_cost:
            reward -= preflight_cost * blocked
        active = (~s.complete[:, None]) & (s.energy > 1e-5)
        return (nxt, h, count), (obs, action, logprob(p, mu, action), v, reward / SCALE, active, target)

    def fragment(carry, white):
        nxt, transitions = jax.lax.scan(step, carry, white)
        return nxt, (carry[1], transitions)

    (end, _, rejected), (hist, (obs, action, lp, v, reward, active, target)) = jax.lax.scan(
        fragment, (start, memory(batch), j.zeros(batch, j.int32)), eps
    )

    # The deadline is terminal. Stop returns on depletion of each aircraft.
    def gae(carry, row):
        nv, adv = carry
        v, r, alive = row
        adv = alive * (r + 0.99 * nv - v + 0.99 * 0.95 * adv)
        return (v * alive, adv), adv

    blank = j.zeros((batch, A))
    flat = lambda x: x.reshape(T, batch, A)
    _, adv = jax.lax.scan(gae, (blank, blank), (flat(v), flat(reward), flat(active)), reverse=True)
    adv = adv.reshape(v.shape)
    returns = adv + v
    axes = (0, 1, 2)
    n = j.maximum(active.sum(axes), 1.0)
    adv = (adv - adv.sum(axes) / n) * active
    adv = adv / j.sqrt((adv**2).sum(axes) / n + 1e-6)
    # The sequence dimension survives shuffling, initial states are detached.
    rows = (obs, action, lp, v, adv, returns, active, target)
    pack = lambda x: x.swapaxes(1, 2).reshape((-1, SEQ, *x.shape[3:]))
    return (end, rejected), (hist.reshape((-1, *hist.shape[2:])), jax.tree.map(pack, rows))


def loss(p, train, steer_loss=0.0, entropy_target=None):
    h, rows = train
    obs, action, oldlp, oldv, adv, returns, active, target = jax.tree.map(lambda x: x.swapaxes(0, 1), rows)
    _, (mean, v) = jax.lax.scan(lambda h, o: policy(p, h, o), h, obs)
    delta = logprob(p, mean, action) - oldlp
    ratio = j.exp(delta)
    clipped = j.clip(ratio, 0.9, 1.1)
    value = oldv + j.clip(v - oldv, -0.1, 0.1)
    normal = j.maximum(active.sum((0, 1)), 1.0)
    avg = lambda x: (x * active).sum((0, 1)) / normal
    critic = 0.5 * avg(j.maximum((v - returns) ** 2, (value - returns) ** 2))
    actor = -avg(j.minimum(ratio * adv, clipped * adv))
    if steer_loss:
        # On-policy ratios use raw samples. Only the auxiliary regression
        # sees the projection, which may be many-to-one and non-differentiable.
        accepted, changed = target
        actor += steer_loss * avg(changed * j.square(mean - accepted).sum(-1))
    entropy = (j.tanh(p["logstd"]) + 0.5 * np.log(2 * np.pi * np.e)).sum(-1)
    regularizer = -0.01 * entropy if entropy_target is None else 0.03 * (entropy - entropy_target) ** 2
    return (actor + 0.1 * critic + regularizer).sum(), (
        critic.mean(),
        entropy.mean(),
        avg(ratio - 1 - delta).mean(),
    )


def build(w, args):
    p = init(args.seed)
    count = args.updates * args.epochs * args.minibatches
    lr = optax.cosine_decay_schedule(args.lr, count, alpha=0.20)
    # Every leaf has leading axis UID, so each policy clips its own gradient.
    opt = optax.chain(optax.clip_by_global_norm(0.5), optax.adam(lr, eps=1.0e-5))
    state = jax.vmap(opt.init)(p)

    def update(carry, key):
        p, _ = carry
        rng, shuffle = jax.random.split(key)
        _, samples = rollout(
            w, p, rng, args.batch, args.variation, args.flight_scale, args.preflight_cost, args.steer_loss
        )
        permute = lambda key: jax.random.permutation(key, args.batch * T // SEQ)
        indices = jax.vmap(permute)(jax.random.split(shuffle, args.epochs))
        indices = indices.reshape((args.minibatches * args.epochs, -1))

        def minibatch(carry, index):
            p, state = carry
            data = jax.tree.map(lambda x: x[index], samples)
            (_, stats), grad = jax.value_and_grad(loss, has_aux=True)(
                p, data, args.steer_loss, args.entropy_target
            )
            changes, state = jax.vmap(opt.update)(grad, state, p)
            return (optax.apply_updates(p, changes), state), stats

        trained, stats = jax.lax.scan(minibatch, carry, indices)
        return trained, jax.tree.map(j.mean, stats)

    def validate(p):
        (end, rejected), _ = rollout(
            w,
            p,
            jax.random.key(731),
            args.validation,
            args.variation,
            args.flight_scale,
            args.preflight_cost,
            args.steer_loss,
        )
        return jax.tree.map(j.mean, dict(jax.vmap(w.summary)(end), rejected=rejected))

    return (p, state), jax.jit(update), jax.jit(validate)


def train(w, args):
    path = Path(args.out)
    path.mkdir(parents=True, exist_ok=False)
    write_json(path / "config.json", vars(args))
    key = jax.random.key(args.seed + 1)
    current, upd, val = build(w, args)
    tick = time.perf_counter()
    upd.lower(current, key).compile()
    val.lower(current[0]).compile()
    compiled = time.perf_counter() - tick
    start = time.perf_counter()
    stats = (0.0, 0.0, 0.0)
    best = -np.inf
    print("compiled", round(compiled, 2), jax.devices()[0].device_kind, flush=True)
    with (path / "curve.csv").open("w") as stream:
        for i in range(args.updates + 1):
            if i:
                current, stats = upd(current, jax.random.fold_in(key, i))
            if i % args.every and i != args.updates:
                continue
            metrics = {k: float(v) for k, v in val(current[0]).items()}
            critic, entropy, kl = map(float, stats)
            row = dict(
                update=i,
                steps_total=i * T * args.batch,
                elapsed=time.perf_counter() - start,
                score=metrics["dcr"] * metrics["fairness"] - 0.18 * metrics["rejected"] / (T * A),
                critic=critic,
                entropy=entropy,
                kl=kl,
                **metrics,
            )
            if not np.isfinite(list(row.values())).all():
                raise FloatingPointError(row)
            if row["score"] > best:
                best = row["score"]
                save(
                    path / "best.npz",
                    current[0],
                    step=i,
                    score=best,
                    city=w.name,
                    flight_scale=args.flight_scale,
                )
            if i == 0:
                out = csv.DictWriter(stream, fieldnames=row, lineterminator="\n")
                out.writeheader()
            out.writerow(row)
            stream.flush()
            print(
                f"{i:5} {row['elapsed']:6.1f}s | dcr {metrics['dcr']:.2%} | fair {metrics['fairness']:.3f} | hit {metrics['hit']:.1f} | rejected {metrics['rejected']:.1f} | charge {metrics['charge']:.1f} | best {best:.4f} | H {entropy:.2f} KL {kl:.4f}",
                flush=True,
            )
    save(path / "final.npz", current[0], step=i, city=w.name, flight_scale=args.flight_scale)
    write_json(
        path / "timing.json",
        {
            "device": jax.devices()[0].device_kind,
            "jax": jax.__version__,
            "compile_s": compiled,
            "steps": i * T * args.batch,
            "seconds": time.perf_counter() - start,
            "sha256": digest(path / "best.npz"),
        },
    )
