"""Render GIFs of a trained policy and the frontier baseline on the same map.

    uv run scripts/render.py --run results/runs/medium_rich_none_ppo_s0 --seed 100000
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import imageio.v3 as iio
import numpy as np
from stable_baselines3 import DQN, PPO

from uavugv.baselines import FrontierPolicy
from uavugv.config import make_config
from uavugv.env import ExplorationEnv
from uavugv.metrics import baseline_act_fn, policy_act_fn, run_episode


def side_by_side(a: list[np.ndarray], b: list[np.ndarray], gap: int = 8) -> list[np.ndarray]:
    n = max(len(a), len(b))
    a = a + [a[-1]] * (n - len(a))
    b = b + [b[-1]] * (n - len(b))
    sep = np.full((a[0].shape[0], gap, 3), 255, dtype=np.uint8)
    return [np.concatenate([x, sep, y], axis=1) for x, y in zip(a, b)]


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--seed", type=int, default=100_000)
    p.add_argument("--difficulty", default=None, help="override eval difficulty")
    p.add_argument("--out", type=Path, default=Path("results/figures"))
    a = p.parse_args(argv)

    meta = json.loads((a.run / "run.json").read_text())
    model = (PPO if meta["algo"] == "ppo" else DQN).load(a.run / "model", device="cpu")
    cfg = make_config(a.difficulty or meta["difficulty"], obs_mode=meta["obs"], team=meta["team"])
    env = ExplorationEnv(cfg)
    m_rl, _, f_rl = run_episode(env, policy_act_fn(model, deterministic=False), a.seed, record=True)
    m_fr, _, f_fr = run_episode(env, baseline_act_fn(FrontierPolicy()), a.seed, record=True)

    a.out.mkdir(parents=True, exist_ok=True)
    path = a.out / f"{a.run.name}_vs_frontier_{a.seed}.gif"
    iio.imwrite(path, side_by_side(f_rl, f_fr), duration=80, loop=0)
    print(f"left: {meta['algo']}/{meta['obs']} cov={m_rl['coverage']:.2f} steps={m_rl['steps']} | "
          f"right: frontier cov={m_fr['coverage']:.2f} steps={m_fr['steps']}\n-> {path}")


if __name__ == "__main__":
    main()
