"""Actor-critic network for the remodularization policy.

A deliberately small shared-trunk MLP (the egocentric observation is only ~21
numbers, so a GNN would be overkill). The shared trunk feeds a categorical
policy head over the six architectural actions and a scalar value head used as
the GAE baseline.
"""

from __future__ import annotations

import torch
from torch import nn
from torch.distributions import Categorical


class ActorCritic(nn.Module):
    """Shared-trunk actor-critic with a categorical policy and scalar value."""

    def __init__(self, obs_dim: int, action_dim: int, hidden_dim: int = 64) -> None:
        """Build the shared trunk plus the policy and value heads."""
        super().__init__()
        self.trunk = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
        )
        self.policy_head = nn.Linear(hidden_dim, action_dim)
        self.value_head = nn.Linear(hidden_dim, 1)
        self._init_weights()

    def _init_weights(self) -> None:
        """Orthogonal init with a small policy gain — standard PPO practice."""
        for layer in self.trunk:
            if isinstance(layer, nn.Linear):
                nn.init.orthogonal_(layer.weight, gain=2.0**0.5)
                nn.init.zeros_(layer.bias)
        nn.init.orthogonal_(self.policy_head.weight, gain=0.01)
        nn.init.orthogonal_(self.value_head.weight, gain=1.0)

    def forward(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (action logits, state value) for a batch of observations."""
        features = self.trunk(obs)
        return self.policy_head(features), self.value_head(features).squeeze(-1)

    @torch.no_grad()
    def act(self, obs: torch.Tensor) -> tuple[int, float, float]:
        """Sample an action; return (action, log-prob, value) as Python scalars."""
        logits, value = self.forward(obs)
        dist = Categorical(logits=logits)
        action = dist.sample()
        return int(action.item()), float(dist.log_prob(action).item()), float(value.item())

    @torch.no_grad()
    def act_greedy(self, obs: torch.Tensor) -> int:
        """Return the arg-max action (deterministic evaluation rollout)."""
        logits, _ = self.forward(obs)
        return int(torch.argmax(logits, dim=-1).item())

    def evaluate(
        self, obs: torch.Tensor, actions: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (log-probs, entropy, values) for given obs/action batches."""
        logits, values = self.forward(obs)
        dist = Categorical(logits=logits)
        return dist.log_prob(actions), dist.entropy(), values
