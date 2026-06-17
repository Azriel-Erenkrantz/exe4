"""Reward shaping for the remodularization MDP.

Implements the brief's

    R_t = α·ΔModularity + β·ΔCohesion − γ·Coupling_Penalty

operationalised with per-step *deltas* (which telescope to the total episode
improvement) plus two structural guards: a penalty for splitting a deployable
skill's members (protecting L1/L2/L3 co-location) and a small step cost that
discourages aimless churn. Coupling enters as −γ·ΔCoupling_ratio, so *reducing*
boundary-crossing weight yields positive reward.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(slots=True)
class RewardWeights:
    """Calibration coefficients (α, β, γ) and structural penalties."""

    alpha: float
    beta: float
    gamma: float
    loading_penalty: float
    invalid_penalty: float
    step_penalty: float
    scale: float

    @classmethod
    def from_config(cls, cfg: dict[str, Any]) -> RewardWeights:
        """Build weights from the ``config/env.json`` dict."""
        rw = cfg["reward_weights"]
        return cls(
            alpha=float(rw["alpha_modularity"]),
            beta=float(rw["beta_cohesion"]),
            gamma=float(rw["gamma_coupling"]),
            loading_penalty=float(cfg["skill_loading_penalty"]),
            invalid_penalty=float(cfg["invalid_action_penalty"]),
            step_penalty=float(cfg["step_penalty"]),
            scale=float(cfg["reward_scale"]),
        )


def step_reward(
    before: dict[str, float],
    after: dict[str, float],
    violations: int,
    invalid: bool,
    weights: RewardWeights,
) -> float:
    """Compute the scalar reward for one transition.

    Only the metric-delta term is amplified by ``scale`` (single-node moves
    shift modularity by ~1e-3); the penalties are already on a human scale.
    """
    d_mod = after["modularity"] - before["modularity"]
    d_coh = after["cohesion"] - before["cohesion"]
    d_coup = after["coupling_ratio"] - before["coupling_ratio"]
    shaped = weights.alpha * d_mod + weights.beta * d_coh - weights.gamma * d_coup
    reward = weights.scale * shaped
    reward -= weights.loading_penalty * violations
    reward -= weights.step_penalty
    if invalid:
        reward -= weights.invalid_penalty
    return float(reward)
