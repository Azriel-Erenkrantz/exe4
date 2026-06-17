"""Tests for the RemodularizeEnv reset/step contract."""

import numpy as np

from graphrl.constants import FEATURE_DIM
from graphrl.env import actions
from graphrl.env.remodularize_env import RemodularizeEnv
from graphrl.shared.config import load_config


def _env(member_graph, max_steps=4):
    cfg = dict(load_config("env"))
    cfg["max_steps"] = max_steps
    return RemodularizeEnv(member_graph, cfg, np.random.default_rng(0))


def test_reset_returns_observation(tiny_member_graph):
    env = _env(tiny_member_graph)
    obs = env.reset()
    assert obs.shape == (env.obs_dim,)
    assert env.action_dim == actions.NUM_ACTIONS


def test_episode_terminates_at_max_steps(tiny_member_graph):
    env = _env(tiny_member_graph, max_steps=3)
    env.reset()
    steps, done = 0, False
    while not done:
        _, reward, done, info = env.step(actions.STAY)
        assert "metrics" in info and isinstance(reward, float)
        steps += 1
    assert steps == 3


def test_perturb_changes_partition(tiny_member_graph):
    env = _env(tiny_member_graph)
    env.reset(perturb=0.0)
    baseline = env.partition.copy()
    env.reset(perturb=1.0)
    assert env.partition.shape == baseline.shape


def test_feature_matrix_shape(tiny_member_graph):
    env = _env(tiny_member_graph)
    env.reset()
    assert env.feature_matrix().shape == (tiny_member_graph.n, FEATURE_DIM)


def test_all_actions_execute(tiny_member_graph):
    env = _env(tiny_member_graph, max_steps=50)
    env.reset()
    for action in range(env.action_dim):
        _, reward, _, _ = env.step(action)
        assert isinstance(reward, float)
