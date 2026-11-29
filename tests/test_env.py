import itertools

import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from uavugv.baselines import FrontierPolicy, RandomPolicy
from uavugv.config import DIFFICULTY, make_config
from uavugv.env import ExplorationEnv
from uavugv.maps import bfs_reachable, generate_map
from uavugv.metrics import baseline_act_fn, run_episode


@pytest.mark.parametrize("obs,team", list(itertools.product(["basic", "rich"], ["none", "blind", "aware"])))
def test_check_env(obs, team):
    env = ExplorationEnv(make_config(obs_mode=obs, team=team))
    check_env(env, skip_render_check=True)
    o, _ = env.reset(seed=0)
    assert env.observation_space.contains(o)


@pytest.mark.parametrize("difficulty", list(DIFFICULTY))
def test_map_fully_connected(difficulty):
    cfg = make_config(difficulty)
    for s in range(20):
        obstacles, starts = generate_map(cfg.size, cfg.obstacle_density, np.random.default_rng(s))
        free = ~obstacles
        assert (bfs_reachable(free, starts[0]) == free).all()
        assert len(set(starts)) == 2 and all(free[p] for p in starts)


@pytest.mark.parametrize("difficulty,team", list(itertools.product(list(DIFFICULTY), ["none", "aware"])))
def test_frontier_reaches_goal(difficulty, team):
    env = ExplorationEnv(make_config(difficulty, team=team))
    for s in range(20):
        m, _, _ = run_episode(env, baseline_act_fn(FrontierPolicy()), seed=s)
        assert m["success"], (s, m)
        assert m["collisions"] == 0


def test_collision_keeps_position_and_penalises():
    env = ExplorationEnv(make_config())
    env.reset(seed=1)
    env.uav = (0, 0)
    env._sense_uav()  # teleported: reveal surroundings first
    _, r, *_ = env.step(0)  # north into boundary
    assert env.uav == (0, 0) and env.collisions == 1
    assert r == pytest.approx(env.cfg.reward.step + env.cfg.reward.collision)


def test_reward_matches_new_cells():
    env = ExplorationEnv(make_config(team="none"))
    env.reset(seed=3)
    rw = env.cfg.reward
    pol = RandomPolicy(0)
    for _ in range(50):
        before = int((env.explored_uav & env.free).sum())
        _, r, term, trunc, info = env.step(pol.act(env))
        new = int((env.explored_uav & env.free).sum()) - before
        expected = rw.step + rw.new_cell * new + (rw.redundant if new == 0 else 0) + (rw.goal if term else 0)
        assert r == pytest.approx(expected)
        assert info["coverage"] == pytest.approx((env.explored_uav & env.free).sum() / env.n_free)
        if term or trunc:
            break


def test_team_modes_share_map_and_seed_determinism():
    a = ExplorationEnv(make_config(team="blind", obs_mode="rich"))
    b = ExplorationEnv(make_config(team="aware", obs_mode="rich"))
    a.reset(seed=7)
    b.reset(seed=7)
    assert (a.obstacles == b.obstacles).all() and a.uav == b.uav and a.ugv.pos == b.ugv.pos
    for _ in range(10):
        a.step(4), b.step(4)
    assert a.explored_ugv.sum() > 0 and (a.explored_ugv == b.explored_ugv).all()
    # blind observation must not contain UGV-only knowledge; aware does
    oa, ob = a._obs(), b._obs()
    assert oa.shape[0] == 8 and ob.shape[0] == 12
    # unknown channel (local view): aware knows at least as much as blind
    assert ob[2].sum() <= oa[2].sum()


def test_rich_obs_egocentric_and_size_free():
    for diff in DIFFICULTY:
        env = ExplorationEnv(make_config(diff, obs_mode="rich"))
        o, _ = env.reset(seed=0)
        assert o.shape == (8, 15, 15)
    env.uav = (0, 0)
    env._sense_uav()
    o = env._obs()
    assert o[3, :7, :].all() and o[3, :, :7].all()  # above/left of UAV is out of bounds
    assert not o[3, 7, 7] and o[1, 7, 7] == 1.0  # centre = UAV cell, explored
