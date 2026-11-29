"""Run every training configuration for Experiments 1-4 (skips finished runs).

    uv run scripts/sweep.py                       # everything, 3 seeds
    uv run scripts/sweep.py --exp 1 2 --seeds 0   # subset
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def experiments(best_algo: str, best_obs: str, steps: int) -> dict[int, list[dict]]:
    base = dict(difficulty="medium", team="none", steps=steps)
    return {
        # 1: single-UAV baseline with the basic spatial observation
        1: [dict(base, algo=a, obs="basic") for a in ("ppo", "dqn")],
        # 2: richer egocentric map ("visual") observation
        2: [dict(base, algo=a, obs="rich") for a in ("ppo", "dqn")],
        # 3: scripted UGV teammate, unobserved vs observed
        3: [dict(base, algo=best_algo, obs=best_obs, team=t) for t in ("blind", "aware")],
        # 4: difficulty levels (medium comes from experiment 1/2)
        4: [dict(base, algo=best_algo, obs=best_obs, difficulty=d,
                 steps=int(steps * (5 / 3 if d == "hard" else 1))) for d in ("easy", "hard")],
    }


def run_name(c: dict, seed: int) -> str:
    return f"{c['difficulty']}_{c['obs']}_{c['team']}_{c['algo']}_s{seed}"


def launch(job):
    c, seed, out = job
    if (out / run_name(c, seed)).exists():  # finished, or still running from an earlier sweep
        return f"skip {run_name(c, seed)}"
    cmd = [sys.executable, str(ROOT / "scripts/train.py"), "--algo", c["algo"], "--obs", c["obs"],
           "--team", c["team"], "--difficulty", c["difficulty"], "--seed", str(seed),
           "--steps", str(c["steps"]), "--out", str(out), "--threads", "2" if c["obs"] == "rich" else "1"]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode:
        return f"FAILED {run_name(c, seed)}\n{res.stderr[-2000:]}"
    return res.stdout.strip().splitlines()[-1]


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--exp", type=int, nargs="+", default=[1, 2, 3, 4])
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--steps", type=int, default=300_000)
    p.add_argument("--best-algo", default="ppo")
    p.add_argument("--best-obs", default="rich")
    p.add_argument("--workers", type=int, default=5)
    p.add_argument("--out", type=Path, default=ROOT / "results/runs")
    a = p.parse_args(argv)

    exps = experiments(a.best_algo, a.best_obs, a.steps)
    jobs = [(c, s, a.out) for e in a.exp for c in exps[e] for s in a.seeds]
    # slowest (rich, DQN, long) first for better packing
    jobs.sort(key=lambda j: (j[0]["obs"] != "rich", j[0]["algo"] != "dqn", -j[0]["steps"]))
    print(f"{len(jobs)} runs, {a.workers} workers", flush=True)
    with ThreadPoolExecutor(a.workers) as ex:
        for msg in ex.map(launch, jobs):
            print(msg, flush=True)


if __name__ == "__main__":
    main()
