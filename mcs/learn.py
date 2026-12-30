"""Compiled multi-agent updates on identical hard forward dynamics."""

from dataclasses import dataclass

import jax
import jax.numpy as j
import optax

from . import policy


@dataclass(frozen=True)
class Train:
    algo: str = "mappo"
    seed: int = 31
    batch: int = 64
    updates: int = 600
    validation: int = 64
    every: int = 25
    lr: float = 0.0
    window: int = 8
    epochs: int = 3
    minibatches: int = 4
    team_pg: float = 0.0

    def __post_init__(self):
        if self.algo == "a2c":
            # A2C consumes the fresh batch exactly once.
            object.__setattr__(self, "epochs", 1)
            object.__setattr__(self, "minibatches", 1)
        if self.team_pg < 0 or (self.team_pg and (self.algo != "mabptt" or self.batch < 2)):
            raise ValueError("team_pg requires MA-BPTT and at least two independent worlds")
        if (
            min(
                self.batch,
                self.updates,
                self.validation,
                self.every,
                self.window,
                self.epochs,
                self.minibatches,
            )
            < 1
            or self.lr < 0
        ):
            raise ValueError("Invalid training parameters")


def optimizer(lr, steps):
    schedule = optax.cosine_decay_schedule(lr, steps, alpha=0.15)
    return optax.chain(optax.clip_by_global_norm(0.5), optax.adam(schedule, eps=1e-5))


def gae(reward, value, gamma=0.98, lam=0.94):
    """Whole episodes with terminal bootstrap zero, time on axis zero."""
    delta = reward + gamma * j.concatenate((value[1:], j.zeros_like(value[:1]))) - value

    def reverse(tail, now):
        adv = now + gamma * lam * tail
        return adv, adv

    return jax.lax.scan(reverse, j.zeros_like(value[0]), delta, reverse=True)[1]


def sample_logp(logp, actions):
    return j.take_along_axis(logp, actions[..., None], -1)[..., 0]


def actor_critic(world, cfg):
    central = cfg.algo == "mappo"
    t, a = world.c.horizon, world.c.agents
    count = t * a * cfg.batch
    if count % cfg.minibatches:
        raise ValueError("Agent decisions must be divisible by minibatches")
    steps = cfg.updates * cfg.epochs * cfg.minibatches
    pi_opt = optimizer(cfg.lr or 0.0025, steps)
    vf_opt = optimizer(0.003, steps)
    dim = 2 * policy.WIDTH
    if central:
        dim = 2 * dim + 3 * a + 4
    actor = policy.actor(cfg.seed)
    critic = policy.network(jax.random.key(cfg.seed + 1), (dim, 48, 48, 1), 0.1)
    initial = (actor, critic, pi_opt.init(actor), vf_opt.init(critic))

    def sample(actor, key):
        start, draws = jax.random.split(key)
        noise = jax.random.gumbel(draws, (t, a, 9))

        def step(s, gumbel):
            options = world.options(s)
            mask = policy.control_mask(world, s, options)
            obs = policy.observe(world, s, options)
            logits = policy.logits(actor, obs, mask)
            action = j.argmax(logits + gumbel, -1)
            logp = sample_logp(jax.nn.log_softmax(logits), action)
            x = policy.value_inputs(world, s, obs, mask, central)
            nxt, team, local, *_ = world.advance(s, action, options)
            return nxt, (obs, mask, x, action, logp, team + 0.6 * local)

        return jax.lax.scan(step, world.reset(start), noise)[1]

    def loss(actor, obs, mask, act, old, adv):
        lp = jax.nn.log_softmax(policy.logits(actor, obs, mask))
        entropy = -(j.exp(lp) * lp).sum(-1).mean()
        if cfg.algo == "a2c":
            policy_loss = -(sample_logp(lp, act) * adv).mean()
            return policy_loss - 0.01 * entropy, (entropy, j.array(0.0))
        diff = sample_logp(lp, act) - old
        ratio = j.exp(j.clip(diff, -15, 15))
        clipped = j.minimum(adv * ratio, adv * j.clip(ratio, 0.8, 1.2))
        return -clipped.mean() - 0.01 * entropy, (entropy, (ratio - 1 - diff).mean())

    @jax.jit
    def update(state, key):
        sample_key, order = jax.random.split(key)
        obs, mask, x, actions, old, reward = jax.vmap(sample, (None, 0), out_axes=1)(
            state[0], jax.random.split(sample_key, cfg.batch)
        )
        values = policy.apply(state[1], x)
        adv = gae(reward, values)
        target = values + adv
        adv = (adv - adv.mean()) / (adv.std() + 1e-6)
        flat = jax.tree.map(
            lambda y: y.reshape(count, *y.shape[3:]), (obs, mask, x, actions, old, adv, target)
        )
        if cfg.algo == "a2c":
            index = j.arange(count)[None]
        else:
            index = jax.vmap(lambda k: jax.random.permutation(k, count))(
                jax.random.split(order, cfg.epochs)
            ).reshape(cfg.epochs * cfg.minibatches, -1)

        def minibatch(state, ids):
            pi, vf, pstate, vstate = state
            o, m, context, actions, logp, advantage, returns = (z[ids] for z in flat)
            (objective, (entropy, kl)), g = jax.value_and_grad(loss, has_aux=True)(
                pi, o, m, actions, logp, advantage
            )

            def regress(critic):
                return optax.huber_loss(policy.apply(critic, context), returns, delta=5.0).mean()

            value_loss, vg = jax.value_and_grad(regress)(vf)
            dp, pstate = pi_opt.update(g, pstate)
            dv, vstate = vf_opt.update(vg, vstate)
            nxt = optax.apply_updates(pi, dp), optax.apply_updates(vf, dv), pstate, vstate
            return nxt, {
                "loss": objective,
                "entropy": entropy,
                "kl": kl,
                "critic": value_loss,
                "gradient": optax.tree.norm(g),
            }

        state, stats = jax.lax.scan(minibatch, state, index)
        return state, dict(reward=reward.mean(), **jax.tree.map(j.mean, stats))

    return initial, update


def score_correction(rewards, joint_logp):
    """Score-function gradient using the other worlds as a time-matched baseline.

    Inputs are [world, time]. The forward value is zero. The extra derivative
    can see discrete assignments that have no useful pathwise derivative.
    """
    returns = gae(rewards.T, j.zeros_like(rewards.T), gamma=0.94, lam=1.0).T
    baseline = (returns.sum(0, keepdims=True) - returns) / (len(returns) - 1)
    adv = jax.lax.stop_gradient(returns - baseline)
    return (adv * (joint_logp - jax.lax.stop_gradient(joint_logp))).mean()


def mabptt(world, cfg):
    """Pathwise team objective with discrete motion and smooth service boundaries."""
    opt = optimizer(cfg.lr or 0.006, cfg.updates)
    actor = policy.actor(cfg.seed)
    initial = actor, opt.init(actor)
    t, a = world.c.horizon, world.c.agents

    def simulate(params, key):
        start, draws = jax.random.split(key)
        noise = jax.random.gumbel(draws, (t, a, 9))

        def step(s, item):
            i, gumbel = item
            s = jax.lax.cond(i % cfg.window == 0, jax.lax.stop_gradient, lambda x: x, s)
            options = world.options(s)
            # Cut only the beacon feedback derivative. Motion, relay and age
            # dynamics still propagate the effects of earlier team decisions.
            obs = jax.lax.stop_gradient(policy.observe(world, s, options))
            logits = policy.logits(params, obs, policy.control_mask(world, s, options))
            scores = logits + gumbel
            action = j.argmax(scores, -1)
            probs = jax.nn.softmax(scores / 1.2)
            nxt, reward, *_ = world.advance(s, action, options, probs)
            if cfg.team_pg:
                logp = sample_logp(jax.nn.log_softmax(logits), action)
                return nxt, (reward, logp.sum())
            return nxt, reward

        _, rewards = jax.lax.scan(jax.checkpoint(step), world.reset(start), (j.arange(t), noise))
        return rewards if cfg.team_pg else rewards.mean()

    @jax.jit
    def update(state, key):
        actor, os = state
        keys = jax.random.split(key, cfg.batch)

        def objective(params):
            batch = jax.vmap(simulate, (None, 0))(params, keys)
            if cfg.team_pg:
                rewards, logp = batch
                return -rewards.mean() - cfg.team_pg * score_correction(rewards, logp)
            return -batch.mean()

        loss, g = jax.value_and_grad(objective)(actor)
        step, os = opt.update(g, os)
        return (optax.apply_updates(actor, step), os), {
            "loss": loss,
            "reward": -loss,
            "gradient": optax.tree.norm(g),
        }

    return initial, update


def build(world, cfg):
    if cfg.algo in ("mappo", "ippo", "a2c"):
        return actor_critic(world, cfg)
    if cfg.algo == "mabptt":
        return mabptt(world, cfg)
    raise ValueError(cfg.algo)
