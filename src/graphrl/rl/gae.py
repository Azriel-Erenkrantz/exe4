"""Generalised Advantage Estimation (GAE).

λ trades Critic bias against variance: λ→0 trusts the value baseline (low
variance, biased), λ→1 approaches Monte-Carlo returns (unbiased, high variance).
The brief fixes λ=0.95 to give long-horizon architectural moves enough credit
without destabilising the update. Kept pure-NumPy so it is unit-testable with
hand-computed expectations and no torch dependency.
"""

from __future__ import annotations

import numpy as np


def compute_gae(
    rewards: np.ndarray,
    values: np.ndarray,
    dones: np.ndarray,
    last_value: float,
    gamma: float,
    lam: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (advantages, returns) via the backward GAE recursion.

    Args:
        rewards: shape (T,) per-step rewards.
        values: shape (T,) value estimate of each visited state.
        dones: shape (T,) 1.0 if the episode terminated at that step.
        last_value: bootstrap value of the state following the final step.
        gamma: discount factor.
        lam: GAE λ.
    """
    steps = len(rewards)
    advantages = np.zeros(steps, dtype=np.float64)
    gae = 0.0
    for t in reversed(range(steps)):
        next_value = last_value if t == steps - 1 else values[t + 1]
        non_terminal = 1.0 - dones[t]
        delta = rewards[t] + gamma * next_value * non_terminal - values[t]
        gae = delta + gamma * lam * non_terminal * gae
        advantages[t] = gae
    returns = advantages + values
    return advantages, returns
