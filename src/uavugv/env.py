"""Grid-world UAV exploration environment with an optional scripted UGV teammate."""

from __future__ import annotations

from typing import Any

import gymnasium as gym
import numpy as np

from .config import EnvConfig
from .maps import MOVES, STAY, generate_map, in_bounds, sense
from .observations import build_observation, observation_space
from .ugv import ScriptedUGV


class ExplorationEnv(gym.Env):
    """A UAV explores an unknown N x N grid.

    * Obstacles are unknown until inside a sensor footprint.
    * Actions: 0=N, 1=S, 2=E, 3=W, 4=stay. Moving into an obstacle or the
      boundary is a collision (position unchanged, penalty).
    * Team modes: ``none`` (UAV alone), ``blind`` (scripted UGV explores too
      but the UAV does not observe it), ``aware`` (UAV observes UGV position and
      the UGV-explored map).
    """

    metadata = {"render_modes": ["rgb_array"], "render_fps": 8}

    def __init__(self, config: EnvConfig | None = None, render_mode: str | None = None):
        super().__init__()
        self.cfg = config or EnvConfig()
        self.render_mode = render_mode
        self.action_space = gym.spaces.Discrete(5)
        self.observation_space = observation_space(self.cfg)
        self.ugv: ScriptedUGV | None = None

    # ------------------------------------------------------------------ state
    @property
    def has_ugv(self) -> bool:
        return self.cfg.team != "none"

    @property
    def team_explored(self) -> np.ndarray:
        if self.has_ugv:
            return self.explored_uav | self.explored_ugv
        return self.explored_uav

    @property
    def uav_knowledge(self) -> np.ndarray:
        """Cells whose content the UAV knows (what its observation is built from)."""
        return self.team_explored if self.cfg.team == "aware" else self.explored_uav

    @property
    def coverage(self) -> float:
        return float((self.team_explored & self.free).sum()) / self.n_free

    # ------------------------------------------------------------------ API
    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        n = self.cfg.size
        self.obstacles, starts = generate_map(n, self.cfg.obstacle_density, self.np_random)
        self.free = ~self.obstacles
        self.n_free = int(self.free.sum())
        self.uav = starts[0]
        self.explored_uav = np.zeros((n, n), dtype=bool)
        self.explored_ugv = np.zeros((n, n), dtype=bool)
        self.visits = np.zeros((n, n), dtype=np.int32)
        self.visits[self.uav] = 1
        self.ugv = ScriptedUGV(starts[-1], self.cfg.ugv_sensor) if self.has_ugv else None

        self._sense_uav()
        if self.ugv is not None:
            self.ugv.sense(self)

        self.steps = 0
        self.collisions = 0
        self.redundant_steps = 0
        self.distance = 0
        self.revisits = 0
        self.steps_to = {0.8: -1, 0.95: -1}
        self._update_milestones()
        return self._obs(), self._info()

    def step(self, action):
        action = int(action)
        rw = self.cfg.reward
        reward = rw.step
        self.steps += 1

        dr, dc = MOVES[action]
        nr, nc = self.uav[0] + dr, self.uav[1] + dc
        collided = action != STAY and (
            not in_bounds(self.cfg.size, nr, nc) or self.obstacles[nr, nc]
        )
        if collided:
            self.collisions += 1
            reward += rw.collision
        elif action != STAY:
            self.uav = (int(nr), int(nc))
            self.distance += 1
            if self.visits[self.uav] > 0:
                self.revisits += 1
            self.visits[self.uav] += 1

        new_cells = self._sense_uav()
        reward += rw.new_cell * new_cells
        if new_cells == 0 and not collided:
            self.redundant_steps += 1
            reward += rw.redundant

        # Scripted teammate moves after the UAV; its discoveries do not reward
        # the UAV directly, but they shrink what is left to explore.
        if self.ugv is not None:
            self.ugv.step(self)

        self._update_milestones()
        terminated = self.coverage >= self.cfg.coverage_goal
        if terminated:
            reward += rw.goal
        truncated = not terminated and self.steps >= self.cfg.episode_limit
        return self._obs(), float(reward), terminated, truncated, self._info()

    # ------------------------------------------------------------------ helpers
    def _sense_uav(self) -> int:
        """Reveal the UAV footprint; return number of free cells new to the team."""
        sl = sense(self.cfg.size, self.uav, self.cfg.uav_sensor)
        before = self.team_explored[sl] & self.free[sl]
        self.explored_uav[sl] = True
        after = self.team_explored[sl] & self.free[sl]
        return int(after.sum() - before.sum())

    def _update_milestones(self):
        cov = self.coverage
        for k in self.steps_to:
            if self.steps_to[k] < 0 and cov >= k:
                self.steps_to[k] = self.steps

    def _obs(self):
        return build_observation(self)

    def _info(self) -> dict[str, Any]:
        return {
            "coverage": self.coverage,
            "collisions": self.collisions,
            "redundant_steps": self.redundant_steps,
            "revisits": self.revisits,
            "distance": self.distance,
            "steps": self.steps,
            "steps_to_80": self.steps_to[0.8],
            "steps_to_95": self.steps_to[0.95],
            "success": self.coverage >= self.cfg.coverage_goal,
        }

    # ------------------------------------------------------------------ render
    def render(self, cell: int = 16):
        known = self.team_explored
        img = np.full((*known.shape, 3), 40, dtype=np.uint8)  # unknown: dark
        img[known & self.free] = (225, 225, 225)
        img[self.explored_ugv & self.free & ~self.explored_uav] = (190, 215, 190)
        img[known & self.obstacles] = (60, 60, 90)
        img[self.obstacles & ~known] = (25, 25, 35)
        if self.ugv is not None:
            img[self.ugv.pos] = (40, 150, 60)
        img[self.uav] = (220, 60, 40)
        return np.kron(img, np.ones((cell, cell, 1), dtype=np.uint8))
