"""Integration-style test of the PPO trainer on the tiny graph."""

import numpy as np

from graphrl.env.remodularize_env import RemodularizeEnv
from graphrl.rl.ppo import PPOTrainer
from graphrl.shared.config import load_config


def _env(member_graph):
    cfg = dict(load_config("env"))
    cfg["max_steps"] = 5
    return RemodularizeEnv(member_graph, cfg, np.random.default_rng(0))


def test_trainer_runs_and_saves(tiny_member_graph, tmp_path):
    env = _env(tiny_member_graph)
    cfg = dict(load_config("ppo"))
    cfg.update(total_iterations=2, rollout_steps=24, minibatch_size=8, hidden_dim=16)
    trainer = PPOTrainer(env, config=cfg, seed=0)
    history = trainer.train(perturb=0.2, log_every=1)

    assert len(history["iteration"]) == 2
    assert len(history["mean_return"]) == 2
    assert all(np.isfinite(history["policy_loss"]))
    checkpoint = tmp_path / "policy.pt"
    trainer.save(str(checkpoint))
    assert checkpoint.exists()
