"""Train one PPO/DQN agent on the exploration environment.

Example:
    uv run scripts/train.py --algo ppo --obs basic --team none --seed 0 --steps 300000
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path

import torch
from stable_baselines3 import DQN, PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import VecNormalize

from uavugv.config import DIFFICULTY, make_config
from uavugv.env import ExplorationEnv
from uavugv.policies import GridCNN

INFO_KEYS = ("coverage", "success", "collisions", "redundant_steps", "steps")


def run_name(a) -> str:
    return f"{a.difficulty}_{a.obs}_{a.team}_{a.algo}_s{a.seed}"


def build_model(algo: str, obs: str, env, seed: int, logdir: Path, ent_coef: float = 0.01, n_epochs: int = 4,
                separate_extractor: bool = False):
    policy_kwargs = dict(features_extractor_class=GridCNN) if obs == "rich" else dict(net_arch=[128, 128])
    if algo == "ppo" and separate_extractor:
        policy_kwargs["share_features_extractor"] = False
    common = dict(seed=seed, device="cpu", verbose=0, tensorboard_log=str(logdir), policy_kwargs=policy_kwargs)
    if algo == "ppo":
        return PPO("MlpPolicy", env, n_steps=256, batch_size=256, n_epochs=n_epochs, ent_coef=ent_coef,
                   learning_rate=3e-4, gamma=0.99, **common)
    return DQN("MlpPolicy", env, buffer_size=100_000, learning_starts=5_000, exploration_fraction=0.2,
               exploration_final_eps=0.05, target_update_interval=2_000, train_freq=4,
               learning_rate=1e-4, gamma=0.99, **common)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--algo", choices=["ppo", "dqn"], default="ppo")
    p.add_argument("--obs", choices=["basic", "rich"], default="basic")
    p.add_argument("--team", choices=["none", "blind", "aware"], default="none")
    p.add_argument("--difficulty", choices=list(DIFFICULTY), default="medium")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--steps", type=int, default=300_000)
    p.add_argument("--out", type=Path, default=Path("results/runs"))
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--ent-coef", type=float, default=0.01, help="PPO entropy bonus")
    p.add_argument("--n-epochs", type=int, default=4, help="PPO epochs per update")
    # PPO defaults chosen in the pilot: with a shared CNN, PPO-rich failed to learn
    # collision avoidance (77% coverage, 0% success); separate actor/critic
    # extractors + reward normalisation gave 93% coverage, 56% success.
    p.add_argument("--separate-extractor", action=argparse.BooleanOptionalAction, default=True,
                   help="PPO: separate actor/critic feature extractors")
    p.add_argument("--norm-reward", action=argparse.BooleanOptionalAction, default=None,
                   help="normalise rewards with VecNormalize (default: on for PPO, off for DQN)")
    a = p.parse_args(argv)

    torch.set_num_threads(a.threads)
    run_dir = a.out / run_name(a)
    run_dir.mkdir(parents=True, exist_ok=True)
    cfg = make_config(a.difficulty, obs_mode=a.obs, team=a.team)

    n_envs = 8 if a.algo == "ppo" else 1
    env = make_vec_env(ExplorationEnv, n_envs=n_envs, seed=a.seed, env_kwargs=dict(config=cfg),
                       monitor_dir=str(run_dir / "monitor"), monitor_kwargs=dict(info_keywords=INFO_KEYS))
    if a.norm_reward is None:
        a.norm_reward = a.algo == "ppo"
    if a.norm_reward:  # observations are already in [0, 1]
        env = VecNormalize(env, norm_obs=False, norm_reward=True)
    model = build_model(a.algo, a.obs, env, a.seed, run_dir / "tb", a.ent_coef, a.n_epochs, a.separate_extractor)

    t0 = time.time()
    model.learn(total_timesteps=a.steps, tb_log_name="train", progress_bar=False)
    elapsed = time.time() - t0
    model.save(run_dir / "model")
    meta = dict(vars(a), out=str(a.out), env_config=asdict(cfg), train_seconds=elapsed)
    (run_dir / "run.json").write_text(json.dumps(meta, indent=2))
    print(f"{run_name(a)}: {a.steps} steps in {elapsed:.0f}s ({a.steps / elapsed:.0f} sps)")


if __name__ == "__main__":
    main()
