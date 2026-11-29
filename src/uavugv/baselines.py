"""Non-learning exploration baselines (operate on the unwrapped env)."""

from __future__ import annotations

import numpy as np

from .env import ExplorationEnv
from .maps import MOVES, STAY, bfs_first_step, frontier_mask, in_bounds


class RandomPolicy:
    """Uniformly random among moves that do not hit a known obstacle/boundary."""

    name = "random"

    def __init__(self, seed: int = 0):
        self.rng = np.random.default_rng(seed)

    def act(self, env: ExplorationEnv) -> int:
        r, c = env.uav
        n = env.cfg.size
        valid = [
            a
            for a, (dr, dc) in enumerate(MOVES[:4])
            if in_bounds(n, r + dr, c + dc) and not env.obstacles[r + dr, c + dc]
        ]
        return int(self.rng.choice(valid)) if valid else STAY


class FrontierPolicy:
    """Greedy nearest-frontier exploration using the UAV's own knowledge
    (same information the RL agent observes)."""

    name = "frontier"

    def act(self, env: ExplorationEnv) -> int:
        known = env.uav_knowledge
        known_free = known & env.free
        a = bfs_first_step(known_free, env.uav, frontier_mask(known_free, ~known))
        return STAY if a is None else a


BASELINES = {"random": RandomPolicy, "frontier": FrontierPolicy}
