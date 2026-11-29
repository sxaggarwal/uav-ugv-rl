"""Episode rollouts and metric collection shared by evaluation and rendering."""

from __future__ import annotations

from typing import Callable

import numpy as np

from .env import ExplorationEnv

# act_fn(env, obs) -> action
ActFn = Callable[[ExplorationEnv, np.ndarray], int]


def run_episode(
    env: ExplorationEnv, act_fn: ActFn, seed: int, record: bool = False
) -> tuple[dict, list[float], list[np.ndarray]]:
    """Run one episode. Returns (final metrics, coverage curve, frames)."""
    obs, info = env.reset(seed=seed)
    total, curve, frames = 0.0, [info["coverage"]], []
    if record:
        frames.append(env.render())
    done = False
    while not done:
        obs, r, term, trunc, info = env.step(act_fn(env, obs))
        total += r
        curve.append(info["coverage"])
        if record:
            frames.append(env.render())
        done = term or trunc
    metrics = {k: info[k] for k in (
        "coverage", "collisions", "redundant_steps", "revisits", "distance",
        "steps", "steps_to_80", "steps_to_95", "success",
    )}
    metrics["return"] = total
    metrics["seed"] = seed
    return metrics, curve, frames


def policy_act_fn(model, deterministic: bool = True) -> ActFn:
    def act(env, obs):
        a, _ = model.predict(obs, deterministic=deterministic)
        return int(a)

    return act


def baseline_act_fn(policy) -> ActFn:
    return lambda env, obs: policy.act(env)
