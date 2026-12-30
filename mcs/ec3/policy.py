"""Path-aware egocentric observations and continuous two-axis control."""
import jax
import jax.numpy as j

from mcs.policy import network

from .world import HORIZON, NEXT, PATH, RADIUS, legal, metrics, reset, step

WIDTH = 20


def make_actor(seed):
    keys = jax.random.split(jax.random.key(seed), 2)
    return jax.vmap(lambda k: network(k, (WIDTH, 64, 64, 2)))(keys)


def mlp(net, x):
    for w, b in net[:-1]:
        x = jax.nn.relu(x @ w + b)
    return x @ net[-1][0] + net[-1][1]


def actor(net, x):
    """Independent parameters per UAV, accepting [..., agent, feature]."""
    result = jax.vmap(mlp, (0, -2), out_axes=-2)(net, x)
    return j.tanh(result) * x[..., :1]


def observe(s, points, visibility=0):
    """Head toward pending work on the assigned half of the map.

    Both agents read a common residual map and their own position. Static
    east/west assignment breaks symmetry at the identical initial position.
    """
    points = j.asarray(points)
    xy = points[:, :2]
    delta = xy - s.pos[:, None]
    dist = j.linalg.norm(delta, axis=-1)
    region = (xy[:, 0] >= 8)[None] == j.arange(2)[:, None]
    jobs = region & (s.remaining[None] > 0)
    available = jobs.any(-1)
    cell = j.array([16, 1])
    start = s.pos.astype(j.int32) @ cell
    end = xy.astype(j.int32) @ cell
    hops = j.asarray(PATH)[start[:, None], end]
    # Geometric ranking avoids detours caused by a cell boundary under
    # the old Manhattan-distance rule. Retain a path cost near walls.
    cost = dist + .2 * hops if visibility else hops + dist * .25
    score = j.where(dist <= RADIUS, dist, 2. + cost)
    target = j.where(jobs, score, j.inf).argmin(-1)
    rows = j.arange(2)
    gap = dist[rows, target]
    direct = delta[rows, target]
    waypoint = j.asarray(NEXT)[start, end[target]] - s.pos
    direction = j.where(((hops[rows, target] <= 1) | (gap <= RADIUS))[:, None], direct, waypoint)
    if visibility:
        # Shortcuts to the actual site in free space, falling back to the
        # grid when a wall occludes any part of the straight segment.
        probe = s.pos[:, None] + direct[:, None] * j.linspace(0., 1., 17)[None, :, None]
        clear = (gap < 4.) & legal(probe).all(-1)
        direction = j.where(clear[:, None], direct, direction)
    scale = j.linalg.norm(direction, axis=-1, keepdims=True)
    along = direction / j.maximum(scale, 1e-6)
    across = j.stack((-along[:, 1], along[:, 0]), axis=-1)
    axes = j.stack((along, across), axis=1) * j.minimum(1., scale[..., None])
    mask = (s.remaining > 0)[None]
    near = (dist <= RADIUS) & mask
    local = j.where(mask & (dist < 2.5), points[:, 2], 0.)
    center = (local[..., None] * delta).sum(1) / j.maximum(1., local.sum(1, keepdims=True))
    features = (
        available, gap <= RADIUS, j.minimum(gap, 3.) / 3., j.minimum(3., hops[rows, target]) / 3.,
        j.minimum(1., scale[:, 0]), s.remaining[target] / 5., points[target, 2],
        near.sum(-1) / 5., (near * points[:, 2]).sum(-1) / 3.,
        jobs.mean(-1), (center * along).sum(-1), (center * across).sum(-1),
        legal(s.pos + along), legal(s.pos + across), legal(s.pos - across),
        s.pos[:, 0] / 16., s.pos[:, 1] / 16., s.energy / 500.,
        j.full(2, s.t / HORIZON), j.minimum(s.visits[target] / 5, 1.),
    )
    return j.stack(features, axis=-1).astype(j.float32), axes


def edge_policy(obs):
    """Approach the sensing boundary, stopping with a 0.05 distance margin."""
    distance, scale = 3 * obs[..., 2], obs[..., 4]
    step = j.clip((distance - 1.05) / j.maximum(scale, .05), .3, 1.)
    step = j.where(obs[..., 3] > .5, 1., step)
    step = j.where(obs[..., 1] > 0, 0., step)
    return j.stack((2 * step - 1, j.zeros_like(step)), axis=-1) * obs[..., :1]


def movement(obs, axes, action, pos):
    # Map [-1,1]^2 to forward thrust [0,1] and cross-track correction [-.5,.5].
    thrust = .5 * (action[:, 0] + 1.) * obs[:, 0]
    straight = thrust[:, None] * axes[:, 0]
    proposed = straight + .5 * thrust[:, None] * action[:, 1:2] * axes[:, 1]
    # Reject a lateral correction into an obstacle before trying the straight waypoint.
    proposed = proposed / j.maximum(j.linalg.norm(proposed, axis=-1, keepdims=True), 1.)
    straight = j.where(legal(pos + straight)[:, None], straight, 0.)
    return j.where(legal(pos + proposed)[:, None], proposed, straight)


def episode(points, net, key, *, method="maddpg", sigma=0., link_range=8., link_weight=0.,
            tape=False, train=False, visibility=0):
    """A full time scan, mapped over worlds in the caller."""
    if method == "random":
        draws = jax.random.uniform(key, (HORIZON, 2, 2), minval=-1., maxval=1.)
    else:
        draws = jax.random.normal(key, (HORIZON, 2, 2)) * sigma

    def tick(s, draw):
        if method == "random":
            move = draw
        else:
            obs, axes = observe(s, points, visibility)
            if method in ("waypoint", "hover"):
                throttle = j.where(obs[:, 1] * (method == "hover") > 0, -1., 1.)
                command = j.stack((throttle, j.zeros_like(throttle)), axis=1)
            elif method == "edge":
                command = edge_policy(obs)
            elif method == "maddpg":
                command = j.clip(actor(net, obs) + draw, -1., 1.) * obs[:, :1]
            else:
                raise ValueError(method)
            move = movement(obs, axes, command, s.pos)
        nxt, reward = step(s, points, move, link_range)
        if train:
            if visibility:
                # Pay for gross travel even at a productive contact; the
                # clipped source reward is otherwise flat around full speed.
                reward = reward - .3 * j.linalg.norm(move, axis=-1)
            return nxt, (obs, command, reward - link_weight * (1 - (nxt.connected - s.connected)))
        return nxt, nxt if tape else None

    end, history = jax.lax.scan(tick, reset(), draws)
    return metrics(end, points), history
