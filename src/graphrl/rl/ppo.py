"""PPO trainer — the custom training loop (no RL framework, no Gymnasium).

Each iteration: collect an on-policy rollout, estimate advantages with GAE,
then run the ε-clipped surrogate update. All hyper-parameters come from
``config/ppo.json`` (ε=0.2, λ=0.95, γ=0.99 by default). A per-iteration history
is accumulated for the report's reward/metric curves.
"""

from __future__ import annotations

import numpy as np
import torch

from graphrl.env.remodularize_env import RemodularizeEnv
from graphrl.rl.gae import compute_gae
from graphrl.rl.networks import ActorCritic
from graphrl.rl.rollout import collect_rollout
from graphrl.rl.update import PPOHyperParams, ppo_update
from graphrl.shared.config import load_config
from graphrl.shared.logging_setup import get_logger

logger = get_logger(__name__)
_HISTORY_KEYS = (
    "iteration", "mean_return", "mean_modularity", "mean_coupling",
    "policy_loss", "value_loss", "entropy", "approx_kl", "clip_fraction",
)


class PPOTrainer:
    """Owns the network, optimiser and the custom PPO training loop."""

    def __init__(
        self, env: RemodularizeEnv, config: dict | None = None, seed: int | None = None
    ) -> None:
        """Seed RNGs and build the network, optimiser and hyper-parameters."""
        cfg = config or load_config("ppo")
        self.cfg = cfg
        seed = int(cfg.get("seed", 0)) if seed is None else seed
        torch.manual_seed(seed)
        self.rng = np.random.default_rng(seed)
        self.device = torch.device(cfg.get("device", "cpu"))
        self.env = env
        self.net = ActorCritic(env.obs_dim, env.action_dim, int(cfg["hidden_dim"])).to(self.device)
        self.optimizer = torch.optim.Adam(self.net.parameters(), lr=float(cfg["learning_rate"]))
        self.gamma = float(cfg["gamma"])
        self.lam = float(cfg["gae_lambda"])
        self.rollout_steps = int(cfg["rollout_steps"])
        self.total_iterations = int(cfg["total_iterations"])
        self.hp = PPOHyperParams(
            clip_epsilon=float(cfg["clip_epsilon"]), value_coef=float(cfg["value_coef"]),
            entropy_coef=float(cfg["entropy_coef"]), max_grad_norm=float(cfg["max_grad_norm"]),
            ppo_epochs=int(cfg["ppo_epochs"]), minibatch_size=int(cfg["minibatch_size"]),
        )
        self.history: dict[str, list[float]] = {k: [] for k in _HISTORY_KEYS}

    def train(self, perturb: float = 0.3, log_every: int = 10) -> dict[str, list[float]]:
        """Run the full training loop and return the accumulated history."""
        obs = self.env.reset(perturb)
        for iteration in range(1, self.total_iterations + 1):
            roll, obs = collect_rollout(
                self.env, self.net, obs, self.rollout_steps, self.device, perturb
            )
            advantages, returns = compute_gae(
                roll.rewards, roll.values, roll.dones, roll.last_value, self.gamma, self.lam
            )
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
            stats = ppo_update(self.net, self.optimizer, self._batch(roll, advantages, returns),
                               self.hp, self.rng)
            self._log(iteration, roll, stats, log_every)
        return self.history

    def _batch(self, roll, advantages, returns) -> dict[str, torch.Tensor]:  # noqa: ANN001
        """Pack a rollout + advantages/returns into device tensors for the update."""
        tens = lambda a, dt: torch.as_tensor(a, dtype=dt, device=self.device)  # noqa: E731
        return {
            "obs": tens(roll.obs, torch.float32), "actions": tens(roll.actions, torch.int64),
            "old_logp": tens(roll.logprobs, torch.float32),
            "advantages": tens(advantages, torch.float32), "returns": tens(returns, torch.float32),
        }

    def _log(self, iteration, roll, stats, log_every) -> None:  # noqa: ANN001
        """Append per-iteration diagnostics to the history (and log periodically)."""
        rets = roll.episode_returns or [float("nan")]
        mods = [m["modularity"] for m in roll.episode_metrics] or [float("nan")]
        coups = [m["coupling"] for m in roll.episode_metrics] or [float("nan")]
        values = (iteration, float(np.mean(rets)), float(np.mean(mods)), float(np.mean(coups)),
                  stats.policy_loss, stats.value_loss, stats.entropy, stats.approx_kl,
                  stats.clip_fraction)
        for key, val in zip(_HISTORY_KEYS, values, strict=True):
            self.history[key].append(val)
        if iteration % log_every == 0 or iteration == 1:
            logger.info(
                "it %3d | return %+.3f | Q %.4f | coupling %.1f | clipfrac %.2f | KL %+.4f",
                iteration, values[1], values[2], values[3], stats.clip_fraction, stats.approx_kl,
            )

    def save(self, path: str) -> None:
        """Persist the policy/value network weights."""
        torch.save(self.net.state_dict(), path)
