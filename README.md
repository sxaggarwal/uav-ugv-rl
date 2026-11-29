# Vision-Based RL for UAV–UGV Exploration in Unknown Environments

CS898BG course project. A UAV learns (PPO / DQN, Stable-Baselines3) to explore
an unknown 2-D grid world, optionally alongside a scripted UGV teammate. The
experiments measure how the **observation representation** and **information
about the teammate** affect exploration efficiency.

## Setup

```sh
uv sync           # Python 3.12 + torch, SB3, gymnasium, ...
uv run pytest     # environment tests
```

## Environment (`src/uavugv/`)

| | |
|---|---|
| World | N×N grid, random obstacles, only the largest connected free region kept; obstacles unknown until sensed |
| UAV | moves N/S/E/W/stay; square sensor of radius `uav_sensor`; hitting an obstacle/boundary = collision (stays in place) |
| UGV | scripted nearest-frontier explorer on the shared map, sensor radius 1, drives only on known-free cells |
| Reward | +0.1 per cell new to the team, −0.01 per step, −0.5 collision, −0.05 step revealing nothing, +5 at 95 % coverage (episode ends) |
| Team modes | `none` (UAV only) · `blind` (UGV explores, UAV can't see it) · `aware` (UAV observes UGV position + UGV-explored map) |
| Difficulty | easy 15×15 / 10 % obstacles / sensor 3 · medium 20×20 / 15 % / 2 · hard 25×25 / 25 % / 1 |

**Observations**

* `basic` – 12-float vector (+3 with `aware`): normalised position, known
  coverage, time, 4 blocked-move flags, fraction of unknown cells
  north/south/east/west. MLP policy.
* `rich` – the "visual" observation: an egocentric, two-scale multi-channel map
  image (8×15×15, or 12×15×15 with `aware`). The channels are known obstacles,
  explored, unknown, out-of-bounds, [UGV position, UGV-explored]. Each channel
  is shown as a full-resolution 15×15 local crop and as the whole map
  mean-pooled to 15×15. CNN policy (`GridCNN`). The shape does not depend on
  the grid size, so a policy can be evaluated zero-shot on other difficulties.

**Baselines:** `random` (random valid move) and `frontier` (greedy BFS to the
nearest frontier using the same knowledge as the agent).

## Running the experiments

```sh
uv run scripts/sweep.py                 # all training runs, Exps 1-4, 3 seeds (skips finished runs)
uv run scripts/evaluate.py              # 100 fixed eval maps per run + baselines + zero-shot cross-difficulty
uv run scripts/plots.py                 # results/figures/*.png, results/tables/*.md
uv run scripts/render.py --run results/runs/medium_rich_none_ppo_s0   # GIF: policy vs frontier
```

Single run: `uv run scripts/train.py --algo ppo --obs rich --team aware --difficulty medium --seed 0`.
TensorBoard: `uv run tensorboard --logdir results/runs`.

| Exp | Question | Runs |
|---|---|---|
| 1 | Single-UAV baseline | PPO, DQN × basic |
| 2 | Observation representation | PPO, DQN × rich (vs. Exp 1) |
| 3 | UGV information | best config × {blind, aware} (vs. none) |
| 4 | Environment difficulty | best config trained on easy/hard (+ medium) and medium policy zero-shot on all levels |

**PPO settings:** separate actor/critic feature extractors and reward
normalisation (`VecNormalize`) are on by default. In the pilot, PPO with a
shared CNN reached 77 % coverage and 0 % success on medium maps and kept
hitting obstacles. These two changes raised it to 93 % coverage and 56 %
success. DQN uses neither.

Evaluation samples actions from the policy by default (`--deterministic` for
greedy). Memoryless greedy policies under partial observability tend to get
stuck in loops.

## Results (3 seeds × 100 fixed eval maps; `results/figures`, `results/tables`)

| Medium, UAV only | Coverage | Success | Steps to 80 % | Redundant steps |
|---|---|---|---|---|
| Frontier (non-learning) | 0.95 | 1.00 | 83 | 23 |
| **PPO-rich** | **0.92** | **0.55** | **92** | **77** |
| DQN-rich | 0.86 | 0.34 | 116 | 98 |
| PPO-basic | 0.77 | 0.15 | 148 | 122 |
| DQN-basic | 0.61 | 0.00 | 192 | 147 |
| Random | 0.45 | 0.00 | 200 | 156 |

* **Exp 1–2:** the richer map observation helps both algorithms a lot
  (coverage +0.15 for PPO and +0.25 for DQN; steps to 80 % −38 % and −40 %).
  PPO beats DQN with either observation.
* **Exp 3:** with PPO-rich, a UGV teammate cuts the steps to 95 % coverage
  from 169 to 103. *Observing* the UGV cuts them further to 88 (−15 %) and
  reduces redundant UAV steps from 52 to 35 (−33 %). The frontier baseline
  shows the same trend.
* **Exp 4:** PPO-rich succeeds on easy maps (96 %) but fails on hard ones
  (25×25, 25 % obstacles, sensor radius 1: 64 % coverage, 0 % success). The
  medium-trained policy transfers to easy maps (94 % coverage) but not to hard
  ones.

**Limitations.**
- No RL agent matches the frontier baseline.
- The scripted UGV is strong: with a random UAV, the team still reaches 95 %
  coverage. This is shown as a reference group in Fig. 4.
- PPO-rich still has about 9 collisions per episode on medium maps.
- The policies are memoryless (no recurrence) and are evaluated with sampled
  actions.

## Layout

```
src/uavugv/   config, maps, env, ugv, observations, policies (GridCNN), baselines, metrics
scripts/      train, sweep, evaluate, plots, render
tests/        environment tests
results/      runs/ (models, logs), eval/, figures/, tables/
```
