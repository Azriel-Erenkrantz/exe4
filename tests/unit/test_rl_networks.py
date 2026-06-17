"""Tests for the ActorCritic network."""

import torch

from graphrl.rl.networks import ActorCritic


def _net():
    torch.manual_seed(0)
    return ActorCritic(obs_dim=21, action_dim=6, hidden_dim=16)


def test_forward_shapes():
    logits, value = _net().forward(torch.randn(4, 21))
    assert logits.shape == (4, 6)
    assert value.shape == (4,)


def test_act_returns_scalars():
    action, logp, value = _net().act(torch.randn(21))
    assert isinstance(action, int) and 0 <= action < 6
    assert isinstance(logp, float) and isinstance(value, float)


def test_act_greedy_is_argmax():
    net = _net()
    obs = torch.randn(21)
    logits, _ = net.forward(obs)
    assert net.act_greedy(obs) == int(torch.argmax(logits))


def test_evaluate_shapes():
    net = _net()
    obs = torch.randn(5, 21)
    actions = torch.randint(0, 6, (5,))
    logp, entropy, values = net.evaluate(obs, actions)
    assert logp.shape == (5,) and entropy.shape == (5,) and values.shape == (5,)
