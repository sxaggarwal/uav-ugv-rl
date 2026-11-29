"""Observation encoders.

* ``basic``: compact hand-crafted spatial vector (for an MLP).
* ``rich``: multi-channel top-down map image (for a CNN) - the "visual"
  observation of the proposal.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import gymnasium as gym
import numpy as np

from .config import EnvConfig
from .maps import MOVES, in_bounds

if TYPE_CHECKING:
    from .env import ExplorationEnv

BASIC_DIM = 2 + 1 + 1 + 4 + 4  # pos, coverage, time, blocked[4], unknown-by-direction[4]
UGV_DIM = 3  # relative offset (2) + ugv-explored fraction


WINDOW = 15  # side of both egocentric views (local full-res, global pooled)


def map_channels(cfg: EnvConfig) -> int:
    # known obstacle, explored-by-UAV, unknown, out-of-bounds [+ UGV pos, UGV-explored]
    return 6 if cfg.team == "aware" else 4


def rich_channels(cfg: EnvConfig) -> int:
    return 2 * map_channels(cfg)


def observation_space(cfg: EnvConfig) -> gym.spaces.Box:
    if cfg.obs_mode == "basic":
        dim = BASIC_DIM + (UGV_DIM if cfg.team == "aware" else 0)
        return gym.spaces.Box(-1.0, 1.0, shape=(dim,), dtype=np.float32)
    return gym.spaces.Box(0.0, 1.0, shape=(rich_channels(cfg), WINDOW, WINDOW), dtype=np.float32)


def build_observation(env: "ExplorationEnv") -> np.ndarray:
    return _basic(env) if env.cfg.obs_mode == "basic" else _rich(env)


def _basic(env: "ExplorationEnv") -> np.ndarray:
    cfg, n = env.cfg, env.cfg.size
    known = env.uav_knowledge
    unknown = ~known
    r, c = env.uav
    blocked = []
    for dr, dc in MOVES[:4]:
        nr, nc = r + dr, c + dc
        blocked.append(float(not in_bounds(n, nr, nc) or (known[nr, nc] and env.obstacles[nr, nc])))
    # fraction of still-unknown cells in each direction (half-planes N,S,E,W)
    regions = [unknown[:r, :], unknown[r + 1 :, :], unknown[:, c + 1 :], unknown[:, :c]]
    unk = [float(x.mean()) if x.size else 0.0 for x in regions]
    known_cov = float((known & env.free).sum()) / env.n_free
    feats = [r / (n - 1), c / (n - 1), known_cov, env.steps / cfg.episode_limit, *blocked, *unk]
    if cfg.team == "aware":
        ur, uc = env.ugv.pos
        feats += [(ur - r) / (n - 1), (uc - c) / (n - 1), float(env.explored_ugv.mean())]
    return np.clip(np.asarray(feats, dtype=np.float32), -1.0, 1.0)


def _rich(env: "ExplorationEnv") -> np.ndarray:
    """Egocentric two-scale map image centred on the UAV.

    The absolute map (C, N, N) is placed in a (C, 2N-1, 2N-1) canvas so the UAV
    is always at the centre (cells outside the world are flagged in the
    out-of-bounds channel). Two WINDOW x WINDOW views are taken from it:
    a full-resolution local crop and the whole canvas mean-pooled down. The
    shape is independent of the grid size.
    """
    cfg, n = env.cfg, env.cfg.size
    known = env.uav_knowledge
    c = map_channels(cfg)
    world = np.zeros((c, n, n), dtype=np.float32)
    world[0] = known & env.obstacles  # known obstacles
    world[1] = env.explored_uav  # explored by UAV
    world[2] = ~known  # unknown
    if cfg.team == "aware":
        world[4][env.ugv.pos] = 1.0  # UGV position
        world[5] = env.explored_ugv  # explored by UGV

    m = 2 * n - 1
    canvas = np.zeros((c, m, m), dtype=np.float32)
    canvas[3] = 1.0  # out-of-bounds everywhere ...
    r0, c0 = n - 1 - env.uav[0], n - 1 - env.uav[1]
    canvas[:, r0 : r0 + n, c0 : c0 + n] = world
    canvas[3, r0 : r0 + n, c0 : c0 + n] = 0.0  # ... except inside the world

    h = WINDOW // 2
    centre = n - 1
    lo, hi = max(0, centre - h), centre + h + 1
    local = np.zeros((c, WINDOW, WINDOW), dtype=np.float32)
    local[3] = 1.0
    crop = canvas[:, lo:hi, lo:hi]
    off = lo - (centre - h)
    local[:, off : off + crop.shape[1], off : off + crop.shape[2]] = crop

    edges = np.linspace(0, m, WINDOW + 1).round().astype(int)
    sums = np.add.reduceat(np.add.reduceat(canvas, edges[:-1], axis=1), edges[:-1], axis=2)
    counts = np.outer(np.diff(edges), np.diff(edges)).astype(np.float32)
    pooled = sums / counts
    return np.concatenate([local, pooled]).clip(0.0, 1.0)
