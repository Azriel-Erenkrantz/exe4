"""Tests for the clipped PPO update."""

import numpy as np
import torch

from graphrl.rl.networks import ActorCritic
from graphrl.rl.update import PPOHyperParams, ppo_update


def test_ppo_update_runs_and_changes_params():
    torch.manual_seed(0)
    net = ActorCritic(21, 6, 16)
    optimizer = torch.optim.Adam(net.parameters(), lr=1e-2)
    n = 32
    batch = {
        "obs": torch.randn(n, 21),
        "actions": torch.randint(0, 6, (n,)),
        "old_logp": torch.randn(n),
        "advantages": torch.randn(n),
        "returns": torch.randn(n),
    }
    hp = PPOHyperParams(0.2, 0.5, 0.01, 0.5, ppo_epochs=2, minibatch_size=16)
    before = [p.clone() for p in net.parameters()]
    stats = ppo_update(net, optimizer, batch, hp, np.random.default_rng(0))

    finite = [stats.policy_loss, stats.value_loss, stats.entropy,
              stats.approx_kl, stats.clip_fraction]
    assert all(np.isfinite(finite))
    assert 0.0 <= stats.clip_fraction <= 1.0
    after = list(net.parameters())
    assert any(not torch.equal(b, a) for b, a in zip(before, after, strict=True))
