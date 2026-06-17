"""Tests for rollout collection and policy evaluation as search."""

import numpy as np
import torch

from graphrl.env.remodularize_env import RemodularizeEnv
from graphrl.rl.evaluate import rollout_metrics, search_best_partition
from graphrl.rl.networks import ActorCritic
from graphrl.rl.rollout import collect_rollout
from graphrl.shared.config import load_config

_DEVICE = torch.device("cpu")


def _env(member_graph):
    cfg = dict(load_config("env"))
    cfg["max_steps"] = 5
    return RemodularizeEnv(member_graph, cfg, np.random.default_rng(0))


def _net(env):
    torch.manual_seed(0)
    return ActorCritic(env.obs_dim, env.action_dim, 16)


def test_collect_rollout_shapes(tiny_member_graph):
    env = _env(tiny_member_graph)
    net = _net(env)
    roll, next_obs = collect_rollout(env, net, env.reset(), 10, _DEVICE, 0.0)
    assert roll.obs.shape == (10, env.obs_dim)
    assert roll.actions.shape == (10,)
    assert next_obs.shape == (env.obs_dim,)
    assert isinstance(roll.last_value, float)


def test_rollout_metrics_includes_start(tiny_member_graph):
    env = _env(tiny_member_graph)
    partition, trajectory, best_step = rollout_metrics(env, _net(env), 8, _DEVICE)
    assert partition.shape == (tiny_member_graph.n,)
    assert len(trajectory) == 9
    assert 0 <= best_step <= 8


def test_search_best_partition(tiny_member_graph):
    env = _env(tiny_member_graph)
    partition, _, _ = search_best_partition(env, _net(env), 6, _DEVICE, restarts=2)
    assert partition.shape == (tiny_member_graph.n,)
