"""Deterministic evaluation rollouts.

Training perturbs the start partition for generalisation; evaluation does the
opposite — it starts from the *true* file-based architecture and lets the
trained policy refactor it greedily, producing the "after" partition and the
per-step metric trajectory the report plots.
"""

from __future__ import annotations

import numpy as np
import torch

from graphrl.env.remodularize_env import RemodularizeEnv
from graphrl.rl.networks import ActorCritic


def rollout_metrics(
    env: RemodularizeEnv,
    net: ActorCritic,
    steps: int,
    device: torch.device,
    *,
    greedy: bool = True,
    score_key: str = "modularity",
) -> tuple[np.ndarray, list[dict], int]:
    """Run the policy from the home partition as a search operator.

    A trained stochastic policy is a *local-search* operator: we run it and keep
    the best partition it visits (by ``score_key``), exactly as search-based
    remodularization does. Returns ``(best_partition, trajectory, best_step)``;
    the trajectory starts at the initial architecture (step 0 = "before"), so
    the reported "after" can never be worse than "before".
    """
    saved_max = env.max_steps
    env.max_steps = steps
    try:
        obs = env.reset(perturb=0.0)
        trajectory = [dict(env._metrics)]
        best_partition = env.partition.copy()
        best_score = env._metrics[score_key]
        best_step = 0
        for step in range(1, steps + 1):
            if greedy:
                action = net.act_greedy(torch.as_tensor(obs, device=device))
            else:
                action, _, _ = net.act(torch.as_tensor(obs, device=device))
            obs, _, _, info = env.step(action)
            trajectory.append(info["metrics"])
            if info["metrics"][score_key] > best_score:
                best_score = info["metrics"][score_key]
                best_partition = env.partition.copy()
                best_step = step
    finally:
        env.max_steps = saved_max
    return best_partition, trajectory, best_step


def search_best_partition(
    env: RemodularizeEnv,
    net: ActorCritic,
    steps: int,
    device: torch.device,
    *,
    restarts: int = 6,
    score_key: str = "modularity",
) -> tuple[np.ndarray, list[dict], int]:
    """Use the policy as a stochastic search operator over several rollouts.

    One deterministic (greedy) rollout plus ``restarts`` stochastic ones; the
    globally best partition found (by ``score_key``) is returned together with
    the trajectory of the rollout that produced it. This is how a trained policy
    is deployed for optimisation — sample, then keep the best.
    """
    from graphrl.metrics.architecture import summarize

    best = rollout_metrics(env, net, steps, device, greedy=True, score_key=score_key)
    best_score = summarize(env.adjacency, best[0])[score_key]
    for _ in range(restarts):
        candidate = rollout_metrics(env, net, steps, device, greedy=False, score_key=score_key)
        score = summarize(env.adjacency, candidate[0])[score_key]
        if score > best_score:
            best, best_score = candidate, score
    return best
