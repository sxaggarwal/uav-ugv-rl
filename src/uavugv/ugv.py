"""Scripted (non-learning) UGV teammate."""

from __future__ import annotations

from typing import TYPE_CHECKING

from .maps import MOVES, bfs_first_step, frontier_mask, sense

if TYPE_CHECKING:
    from .env import ExplorationEnv


class ScriptedUGV:
    """Ground robot that greedily drives to the nearest frontier of the shared
    team map. It can only traverse known-free cells and has a short sensor."""

    def __init__(self, pos: tuple[int, int], sensor: int):
        self.pos = pos
        self.sensor = sensor
        self.distance = 0

    def sense(self, env: "ExplorationEnv") -> None:
        env.explored_ugv[sense(env.cfg.size, self.pos, self.sensor)] = True

    def step(self, env: "ExplorationEnv") -> None:
        known = env.team_explored
        known_free = known & env.free
        action = bfs_first_step(known_free, self.pos, frontier_mask(known_free, ~known))
        if action is not None:
            dr, dc = MOVES[action]
            self.pos = (self.pos[0] + int(dr), self.pos[1] + int(dc))
            self.distance += 1
        self.sense(env)
