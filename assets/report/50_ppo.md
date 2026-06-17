---

## Stage 3 — PPO + GAE as the reverse-engineering engine

The agent (`src/graphrl/rl/`) is a small shared-trunk **actor-critic** MLP (hidden = %%hidden%%)
trained with a hand-written PPO loop — no Stable-Baselines3, no RLlib, no Gymnasium — so the
variable-module-count dynamics are handled directly.

**Custom training loop** (`ppo.py`), each of %%train_iters%% iterations:

1. **Collect** a %%rollout_steps%%-step on-policy rollout, resetting (with a partition
   perturbation that creates fresh remodularization headroom) at episode ends.
2. **Estimate advantages** with **GAE(λ = %%gae_lambda%%)**, γ = %%gamma%% — balancing the
   Critic's local bias against the long-horizon credit of multi-step architectural moves.
3. **Update** with the **ε-clipped surrogate (ε = %%clip_eps%%)** for %%ppo_epochs%% epochs of
   minibatch SGD (Adam, lr = %%lr%%), plus a value loss and entropy bonus, with gradient clipping.

**Why clipping matters here.** The ε = %%clip_eps%% trust region keeps each policy step small, so
graph re-organisation happens *gradually* — the agent cannot lurch into a degenerate partition
and collapse the policy. The exploration/clip-fraction panel in the training figure shows the
update staying well inside the trust region (low approximate KL).

**Deployment = stochastic search.** A trained policy is a *local-search operator*. At evaluation
we start from the **true file architecture** and run the policy as a search: one greedy rollout
plus %%restarts%% stochastic restarts of %%eval_steps%% steps each, keeping the best partition
found (by modularity). The best partition appeared at search step **%%best_step%%**. This is the
standard way search-based remodularization deploys a learned heuristic, and it guarantees the
reported "after" is never worse than "before".

![Training curves](%%fig_training_curves%%)
