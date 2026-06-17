"""Tests for the reward weights and shaped step reward."""

from graphrl.env.reward import RewardWeights, step_reward

_W = RewardWeights(
    alpha=1.0, beta=0.5, gamma=0.5, loading_penalty=0.25,
    invalid_penalty=0.05, step_penalty=0.01, scale=10.0,
)
_BASE = {"modularity": 0.5, "cohesion": 0.5, "coupling_ratio": 0.2}


def test_from_config_reads_weights():
    cfg = {
        "reward_weights": {"alpha_modularity": 1.0, "beta_cohesion": 0.2, "gamma_coupling": 0.3},
        "skill_loading_penalty": 0.25, "invalid_action_penalty": 0.05,
        "step_penalty": 0.01, "reward_scale": 50.0,
    }
    weights = RewardWeights.from_config(cfg)
    assert weights.alpha == 1.0 and weights.beta == 0.2 and weights.scale == 50.0


def test_modularity_gain_is_rewarded():
    after = {**_BASE, "modularity": 0.6}
    reward = step_reward(_BASE, after, 0, False, _W)
    # +0.1 * alpha * scale - step_penalty
    assert abs(reward - (10.0 * 0.1 - 0.01)) < 1e-9


def test_coupling_reduction_is_rewarded():
    after = {**_BASE, "coupling_ratio": 0.1}
    reward = step_reward(_BASE, after, 0, False, _W)
    assert reward > 0  # -gamma * (negative delta) > 0


def test_violations_and_invalid_are_penalised():
    reward = step_reward(_BASE, dict(_BASE), 2, True, _W)
    assert abs(reward - (-0.25 * 2 - 0.01 - 0.05)) < 1e-9
