"""Accelerated constrained MAPPO with on-policy Bayesian transition updates."""

import csv
from pathlib import Path
from time import perf_counter

import jax
import jax.numpy as j
import numpy as np
import optax

from mcs.train import digest, save, write_json

from . import model, vime
from .env import A, K, P, T


def logprob(logits, a):
    return j.take_along_axis(jax.nn.log_softmax(logits, -1), a[..., None], axis=-1)[..., 0]


def deploy(w, method, prior, record=False):
    def run(p, keys, noise):
        rng = jax.vmap(lambda k: jax.random.split(k, 2))(keys)
        first = jax.vmap(lambda key: w.reset(key, noise))(rng[:, 0])
        u = jax.vmap(lambda k: jax.random.gumbel(k, (T, A, K)))(rng[:, 1]).swapaxes(0, 1)

        def step(s, white):
            x = jax.vmap(lambda state: model.features(w, state))(s)
            logit = model.controller(p, x, method, prior)
            a = (logit + (0.0 if method == "argmax" else white)).argmax(-1)
            nxt, (_, _, ids, take) = jax.vmap(w.step)(s, a)
            return nxt, (nxt.node[0], a[0], ids[0], take[0]) if record else ()

        end, trace = jax.lax.scan(step, first, u)
        return jax.vmap(w.summary)(end), trace

    return jax.jit(run)


def first_credit(ids, before):
    """Each point can credit one vehicle per period, including a valid empty visit."""
    n = len(before)
    order = j.arange(ids.size).reshape(ids.shape)
    winner = j.full(n + 1, ids.size).at[ids].min(order)
    return ((winner[ids] == order) & (j.append(before, 1)[ids] == 0)).sum(-1)


def sample(w, p, multipliers, key, args):
    k1, k2 = jax.random.split(key)
    first = jax.vmap(w.reset)(jax.random.split(k1, args.batch))
    u = jax.random.gumbel(k2, (T, args.batch, A, K))

    def step(s, white):
        x = jax.vmap(lambda state: model.features(w, state))(s)
        logit, v = model.forward(p, x, args.prior)
        a = (logit + white).argmax(-1)
        nxt, (dc, bonus, ids, take) = jax.vmap(w.step)(s, a)
        lam = multipliers[s.t[0] // P]
        dual = (j.append(lam, 0.0)[ids] * (take > 0)).sum(-1)
        extrinsic = (dc - 2.0) / 100.0
        extra = args.dual * dual + args.lift * j.clip(bonus / 100.0, -1.0, 1.0)
        if args.coverage:
            unique = jax.vmap(first_credit)(ids, s.visits[:, s.t[0] // P])
            extra += args.coverage * unique
        if args.ride_cost:
            extra -= args.ride_cost * ((a == 25) | (a == 26))
        obs, target = vime.inputs(w.nodes[s.node], a, w.nodes[nxt.node])
        return nxt, (x, a, logprob(logit, a), v, extrinsic + extra, obs, target)

    return jax.lax.scan(step, first, u)


def advantage(r, v):
    def one(carry, data):
        nxt, g = carry
        rew, val = data
        g = rew + 0.99 * nxt - val + 0.99 * 0.95 * g
        return (val, g), g

    zero = j.zeros_like(v[0])
    _, g = jax.lax.scan(one, (zero, zero), (r, v), reverse=True)
    return (g - g.mean((0, 1))) / (g.std((0, 1)) + 1.0e-6), v + g


def loss(p, batch, args):
    x, a, oldlp, oldv, g, target = batch
    logit, v = model.forward(p, x, args.prior)
    delta = logprob(logit, a) - oldlp
    ratio = j.exp(delta)
    actor = -j.minimum(g * ratio, g * j.clip(ratio, 0.8, 1.2)).mean()
    clipped = oldv + j.clip(v - oldv, -0.2, 0.2)
    critic = 0.5 * j.maximum((v - target) ** 2, (clipped - target) ** 2).mean()
    entropy = -(jax.nn.log_softmax(logit) * jax.nn.softmax(logit)).sum(-1).mean()
    return actor + 0.2 * critic - args.entropy * entropy, (critic, entropy, (ratio - 1 - delta).mean())


def update_dual(lam, visits, rate):
    return j.clip(lam + rate * (1 - visits.mean(0)), 0.0, 5.0)


def build(w, args):
    p = model.init(args.seed)
    bnn = vime.init(args.seed + 1)
    lam = jax.random.uniform(jax.random.key(args.seed + 2), (2, w.n))
    decay = optax.cosine_decay_schedule(args.lr, args.updates * args.epochs * 4, alpha=0.2)
    opt = optax.chain(optax.clip_by_global_norm(0.5), optax.adam(decay, eps=1.0e-5))
    vi = optax.adam(0.002)
    initial = (p, opt.init(p), bnn, vi.init(bnn), lam)

    def update(carry, key):
        p, state, bnn, bstate, lam = carry
        k1, k2, k3, k4 = jax.random.split(key, 4)
        end, (x, a, lp, v, r, obs, target) = sample(w, p, lam, k1, args)
        lam = update_dual(lam, end.visits, 0.001)
        if args.vime:
            info = vime.normalize(vime.information(bnn, k2, obs, target))
            r += args.vime * info

            def fit(carry, key):
                bnn, bstate = carry
                sample_key, fit_key = jax.random.split(key)
                idx = jax.random.randint(sample_key, (400,), 0, T * args.batch * A)
                independent = obs.reshape(-1, 31)[idx], target.reshape(-1, 3)[idx]
                objective, grad = jax.value_and_grad(vime.objective)(bnn, fit_key, *independent)
                change, bstate = vi.update(grad, bstate, bnn)
                return (optax.apply_updates(bnn, change), bstate), objective

            (bnn, bstate), kl = jax.lax.scan(fit, (bnn, bstate), jax.random.split(k3, 10))
        else:
            info = kl = j.array(0.0)
        g, returns = advantage(r, v)
        data = jax.tree.map(lambda t: t.reshape(T * args.batch, *t.shape[2:]), (x, a, lp, v, g, returns))

        def mini(carry, idx):
            p, state = carry
            batch = jax.tree.map(lambda x: x[idx], data)
            (_, stats), grad = jax.value_and_grad(lambda y: loss(y, batch, args), has_aux=True)(p)
            change, state = opt.update(grad, state, p)
            return (optax.apply_updates(p, change), state), stats

        perm = jax.vmap(lambda key: jax.random.permutation(key, T * args.batch))(
            jax.random.split(k4, args.epochs)
        )
        (p, state), stats = jax.lax.scan(mini, (p, state), perm.reshape(4 * args.epochs, -1))
        return (p, state, bnn, bstate, lam), jax.tree.map(j.mean, (*stats, info, kl, lam))

    return initial, jax.jit(update)


def train(w, args):
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    write_json(out / "config.json", vars(args))
    state, update = build(w, args)
    key = jax.random.key(args.seed + 3)
    valkeys = jax.random.split(jax.random.key(12345), args.validation)
    validate = deploy(w, "trained", args.prior)
    start = perf_counter()
    update.lower(state, key).compile()
    validate.lower(state[0], valkeys, 5.0).compile()
    compiled = perf_counter() - start
    print("compiled", round(compiled, 1), jax.devices()[0].device_kind, flush=True)
    start = perf_counter()
    stats = (0.0,) * 6
    best = -np.inf
    with (out / "curve.csv").open("w") as stream:
        for i in range(args.updates + 1):
            if i:
                state, stats = update(state, jax.random.fold_in(key, i))
            if i % args.every and i != args.updates:
                continue
            result, _ = validate(state[0], valkeys, 5.0)
            scores = {k: float(v.mean()) for k, v in result.items()}
            score = scores["collected"] - scores["violation"]
            score -= args.selection_ride * scores["rides"]
            critic, entropy, kl, novel, vi_loss, price = map(float, stats)
            row = dict(
                update=i,
                steps=i * T * args.batch,
                elapsed=perf_counter() - start,
                score=score,
                critic=critic,
                entropy=entropy,
                kl=kl,
                novelty=novel,
                bnn=vi_loss,
                price=price,
                **scores,
            )
            if not np.isfinite(list(row.values())).all():
                raise FloatingPointError(row)
            if i == 0:
                writer = csv.DictWriter(stream, fieldnames=row, lineterminator="\n")
                writer.writeheader()
            writer.writerow(row)
            stream.flush()
            if score > best:
                best = score
                save(out / "best.npz", state[0], step=i, score=best, prior=args.prior)
            print(
                f"{i:4} {row['elapsed']:6.1f}s | collect {scores['collected']:.2%} | missed {scores['violation']:.2%} | repeat {scores['repeat']:.2%} | rides {scores['rides']:.2f} | H {entropy:.2f} | best {best:.4f}",
                flush=True,
            )
    save(out / "final.npz", state[0], step=i, prior=args.prior)
    write_json(
        out / "timing.json",
        {
            "compile_s": compiled,
            "seconds": perf_counter() - start,
            "steps": i * T * args.batch,
            "device": jax.devices()[0].device_kind,
            "jax": jax.__version__,
            "sha256": digest(out / "best.npz"),
        },
    )
