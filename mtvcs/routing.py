"""Planning prior on legal half-unit actions; used by both actor and learner."""

import jax.numpy as j
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

UNREACHABLE = 32000


def table(xy, amounts, stations, wall, radius, moves):
    """Distance to the *serving* cells of each site, plus the closest depot.

    Mirror the six collision probes used by the simulator. A site cannot be
    serviced from a charging position, even when both ranges overlap.
    """
    cell = np.indices((32, 32)).reshape(2, -1).T
    grid = cell / 2
    target = grid[:, None] + moves
    valid = ((target >= 0) & (target < 16)).all(-1)
    for alpha in (1 / 4, 1 / 3, 1 / 2, 2 / 3, 3 / 4, 1):
        probe = np.floor(grid[:, None] + moves * alpha).astype(int).clip(0, 15)
        valid &= ~wall[probe[..., 0], probe[..., 1]]
    free = ~wall[cell[:, 0] // 2, cell[:, 1] // 2]
    src, a = np.where(valid & free[:, None] & np.any(moves != 0, -1))
    dst = (target[src, a] * 2).astype(int) @ [32, 1]
    graph = csr_matrix(
        (np.linalg.norm(moves[a], axis=-1), (dst, src)), shape=(1024, 1024)
    )
    charge = np.linalg.norm(grid[:, None] - stations, axis=-1).min(1) <= radius
    jobs = (np.linalg.norm(grid[:, None] - xy, axis=-1) <= radius) & (amounts > 0)
    goals = np.column_stack((jobs & ~charge[:, None], charge))
    routes = np.full((1024, len(amounts) + 1), UNREACHABLE, np.uint16)
    for idx, mask in enumerate(goals.T):
        if (free & mask).any():
            length = dijkstra(graph, indices=np.flatnonzero(free & mask), min_only=True)
            routes[:, idx] = np.minimum(UNREACHABLE, np.rint(length * 8)).astype(
                np.uint16
            )
    return routes


def prior(task, state, geo, features):
    pos, distance, _, near = geo
    cell = j.array([32, 1])
    origin = j.rint(state.pos * 2).astype(j.int32).clip(0, 31) @ cell
    future = j.rint(pos * 2).astype(j.int32).clip(0, 31) @ cell
    costs = task.route[origin].astype(j.float32)
    work = (state.left > 1e-5) & (costs[:, :-1] < UNREACHABLE)
    region = (task.xy[:, 0] >= 8) == j.arange(2)[:, None]
    # If the teammate runs out of energy, cover their remaining work.
    jobs = work & (region | (state.energy[::-1, None] <= 0.003))
    active = jobs.any(-1)
    target = j.where(jobs, costs[:, :-1] - task.amount * 0.7, j.inf).argmin(-1)
    home = (state.energy < 5.0) | ((near[:, 12] <= task.radius) & (state.energy < 25.0))
    index = j.where(home, len(task.amount), target)
    remaining = task.route[future, index[:, None]].astype(j.float32)
    progress = (costs[j.arange(2), index, None] - remaining) / 8.0
    utility = 4 * features[..., 1] + features[..., 2]
    idle = distance < 1e-5
    hold = idle & (features[..., 0] > 1e-5)
    score = (
        9 * progress
        - 4 * distance
        + j.where(home[:, None], 3 * (near <= task.radius), utility + 5 * hold)
    )
    score -= 5 * idle * (costs[j.arange(2), index, None] > 0)
    return j.where(active[:, None], score, j.where(idle, 0.0, -1e8))
