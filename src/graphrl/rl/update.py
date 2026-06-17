"""The clipped PPO surrogate update (the trust-region core).

Implements the ε-clipped objective that keeps each policy step inside the
trust region so graph re-organisation happens gradually and never collapses the
policy. Factored out of the trainer so the optimisation maths is unit-testable
in isolation from rollout collection.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from graphrl.rl.networks import ActorCritic


@dataclass(slots=True)
class UpdateStats:
    """Diagnostics returned from one iteration's worth of epochs."""

    policy_loss: float
    value_loss: float
    entropy: float
    approx_kl: float
    clip_fraction: float


@dataclass(slots=True)
class PPOHyperParams:
    """Optimisation knobs for :func:`ppo_update`."""

    clip_epsilon: float
    value_coef: float
    entropy_coef: float
    max_grad_norm: float
    ppo_epochs: int
    minibatch_size: int


def ppo_update(
    net: ActorCritic,
    optimizer: torch.optim.Optimizer,
    batch: dict[str, torch.Tensor],
    hp: PPOHyperParams,
    rng: np.random.Generator,
) -> UpdateStats:
    """Run ``ppo_epochs`` of minibatch SGD on the clipped surrogate objective."""
    n = batch["obs"].shape[0]
    last = UpdateStats(0.0, 0.0, 0.0, 0.0, 0.0)
    for _ in range(hp.ppo_epochs):
        order = rng.permutation(n)
        for start in range(0, n, hp.minibatch_size):
            idx = order[start : start + hp.minibatch_size]
            logp, entropy, values = net.evaluate(batch["obs"][idx], batch["actions"][idx])
            ratio = torch.exp(logp - batch["old_logp"][idx])
            adv = batch["advantages"][idx]
            surr1 = ratio * adv
            surr2 = torch.clamp(ratio, 1.0 - hp.clip_epsilon, 1.0 + hp.clip_epsilon) * adv
            policy_loss = -torch.min(surr1, surr2).mean()
            value_loss = ((values - batch["returns"][idx]) ** 2).mean()
            entropy_mean = entropy.mean()
            loss = policy_loss + hp.value_coef * value_loss - hp.entropy_coef * entropy_mean

            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), hp.max_grad_norm)
            optimizer.step()

            with torch.no_grad():
                clipped = ratio.gt(1.0 + hp.clip_epsilon) | ratio.lt(1.0 - hp.clip_epsilon)
                last = UpdateStats(
                    float(policy_loss.item()), float(value_loss.item()),
                    float(entropy_mean.item()),
                    float((batch["old_logp"][idx] - logp).mean().item()),
                    float(clipped.float().mean().item()),
                )
    return last
