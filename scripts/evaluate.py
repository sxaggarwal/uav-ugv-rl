"""Evaluate trained runs and non-learning baselines on a fixed set of maps.

Every method is evaluated on the same eval seeds (disjoint seed range from
training). Trained policies are also evaluated zero-shot on the other
difficulty levels (cross-difficulty generalisation, Experiment 4).

Outputs (in --out, default results/eval):
  episodes.csv  one row per (method, eval difficulty, episode)
  curves.npz    coverage-vs-step curves (mean over episodes) per method
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from stable_baselines3 import DQN, PPO

from uavugv.baselines import BASELINES
from uavugv.config import DIFFICULTY, make_config
from uavugv.env import ExplorationEnv
from uavugv.metrics import baseline_act_fn, policy_act_fn, run_episode

EVAL_SEED0 = 100_000


def mean_curve(curves: list[list[float]], length: int) -> np.ndarray:
    out = np.empty((len(curves), length))
    for i, c in enumerate(curves):
        c = np.asarray(c[:length])
        out[i] = np.pad(c, (0, length - len(c)), mode="edge")
    return out.mean(0)


def evaluate(act_fn_factory, cfg, n_episodes: int, labels: dict):
    env = ExplorationEnv(cfg)
    rows, curves = [], []
    for i in range(n_episodes):
        m, curve, _ = run_episode(env, act_fn_factory(env), seed=EVAL_SEED0 + i)
        rows.append({**labels, **m, "episode": i})
        curves.append(curve)
    return rows, mean_curve(curves, cfg.episode_limit + 1)


def load_model(run_dir: Path):
    meta = json.loads((run_dir / "run.json").read_text())
    cls = PPO if meta["algo"] == "ppo" else DQN
    # both observation types have a grid-size-independent shape, so a policy
    # trained on one difficulty can be evaluated zero-shot on the others
    return cls.load(run_dir / "model", device="cpu")


def eval_run(job):
    run_dir, eval_diff, n, deterministic = job
    torch.set_num_threads(1)
    meta = json.loads((Path(run_dir) / "run.json").read_text())
    cfg = make_config(eval_diff, obs_mode=meta["obs"], team=meta["team"])
    model = load_model(Path(run_dir))
    labels = dict(method=meta["algo"], algo=meta["algo"], obs=meta["obs"], team=meta["team"],
                  train_difficulty=meta["difficulty"], eval_difficulty=eval_diff, train_seed=meta["seed"],
                  run=Path(run_dir).name)
    rows, curve = evaluate(lambda env: policy_act_fn(model, deterministic), cfg, n, labels)
    return rows, (f"{labels['run']}@{eval_diff}", curve)


def eval_baseline(job):
    name, diff, team, n = job
    cfg = make_config(diff, team=team)
    labels = dict(method=name, algo=name, obs="-", team=team, train_difficulty="-",
                  eval_difficulty=diff, train_seed=0, run=name)
    rows, curve = evaluate(lambda env: baseline_act_fn(BASELINES[name]()), cfg, n, labels)
    return rows, (f"{name}_{team}@{diff}", curve)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--runs", type=Path, default=Path("results/runs"))
    p.add_argument("--out", type=Path, default=Path("results/eval"))
    p.add_argument("--episodes", type=int, default=100)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--no-cross", action="store_true", help="skip cross-difficulty evaluation")
    p.add_argument("--deterministic", action="store_true",
                   help="greedy actions (default: sample from the policy; memoryless greedy "
                        "policies tend to get stuck in loops under partial observability)")
    a = p.parse_args(argv)

    run_dirs = sorted(d for d in a.runs.iterdir() if (d / "model.zip").exists())
    run_jobs, settings = [], set()
    for d in run_dirs:
        meta = json.loads((d / "run.json").read_text())
        diffs = [meta["difficulty"]] if a.no_cross else list(DIFFICULTY)
        for ed in diffs:
            run_jobs.append((str(d), ed, a.episodes, a.deterministic))
            settings.add((ed, meta["team"]))
    base_jobs = [(b, diff, team, a.episodes) for diff, team in sorted(settings) for b in BASELINES]

    rows, curves = [], {}
    with ProcessPoolExecutor(a.workers) as ex:
        for r, (key, curve) in [*ex.map(eval_baseline, base_jobs), *ex.map(eval_run, run_jobs)]:
            rows += r
            curves[key] = curve
    a.out.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(a.out / "episodes.csv", index=False)
    np.savez_compressed(a.out / "curves.npz", **curves)

    same = df[(df.train_difficulty == df.eval_difficulty) | (df.train_difficulty == "-")]
    summary = same.groupby(["eval_difficulty", "team", "method", "obs"]).agg(
        coverage=("coverage", "mean"), success=("success", "mean"), steps=("steps", "mean"),
        collisions=("collisions", "mean"), redundant=("redundant_steps", "mean"), ret=("return", "mean"),
    ).round(3)
    print(summary.to_string())
    print(f"\n{len(df)} episodes -> {a.out}/episodes.csv")


if __name__ == "__main__":
    main()
