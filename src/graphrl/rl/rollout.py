"""On-policy rollout collection for the custom PPO training loop.

Steps the environment ``steps`` times under the current policy, resetting (with
a configurable perturbation that gives every episode fresh remodularization
headroom) whenever an episode ends. Returns flat NumPy arrays plus the
bootstrap value of the trailing state — everything GAE needs.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch

from graphrl.env.remodularize_env import RemodularizeEnv
from graphrl.rl.networks import ActorCritic


@dataclass(slots=True)
class Rollout:
    """A flat batch of on-policy transitions ready for GAE + PPO."""

    obs: np.ndarray
    actions: np.ndarray
    logprobs: np.ndarray
    rewards: np.ndarray
    values: np.ndarray
    dones: np.ndarray
    last_value: float
    episode_returns: list[float] = field(default_factory=list)
    episode_metrics: list[dict] = field(default_factory=list)


def collect_rollout(
    env: RemodularizeEnv,
    net: ActorCritic,
    start_obs: np.ndarray,
    steps: int,
    device: torch.device,
    perturb: float,
) -> tuple[Rollout, np.ndarray]:
    """Run ``steps`` env steps under ``net``; return (rollout, next_start_obs)."""
    obs_buf = np.zeros((steps, env.obs_dim), dtype=np.float32)
    act_buf = np.zeros(steps, dtype=np.int64)
    logp_buf = np.zeros(steps, dtype=np.float64)
    rew_buf = np.zeros(steps, dtype=np.float64)
    val_buf = np.zeros(steps, dtype=np.float64)
    done_buf = np.zeros(steps, dtype=np.float64)
    roll = Rollout(obs_buf, act_buf, logp_buf, rew_buf, val_buf, done_buf, 0.0)

    obs = start_obs
    episode_return = 0.0
    for t in range(steps):
        action, logp, value = net.act(torch.as_tensor(obs, device=device))
        next_obs, reward, done, info = env.step(action)
        obs_buf[t], act_buf[t], logp_buf[t] = obs, action, logp
        rew_buf[t], val_buf[t], done_buf[t] = reward, value, float(done)
        episode_return += reward
        if done:
            roll.episode_returns.append(episode_return)
            roll.episode_metrics.append(info["metrics"])
            episode_return = 0.0
            next_obs = env.reset(perturb)
        obs = next_obs

    with torch.no_grad():
        _, last_value = net.forward(torch.as_tensor(obs, device=device))
    roll.last_value = float(last_value.item())
    return roll, obs
