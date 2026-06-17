# PRD (Mechanism) — PPO + GAE Custom Training Loop

Version 1.0.0. Hand-written; no Stable-Baselines3 / RLlib / Gymnasium.

## Networks

Shared-trunk **actor-critic** MLP (`rl/networks.ActorCritic`): `Linear(obs→h)→Tanh→Linear(h→h)→
Tanh`, then a categorical **policy head** (6 logits) and a scalar **value head**. Orthogonal init
(policy gain 0.01). `act` samples (action, log-prob, value); `act_greedy` is arg-max; `evaluate`
returns (log-probs, entropy, values) for a batch.

## GAE (`rl/gae.compute_gae`)

Backward recursion, pure NumPy (unit-testable):

```
δ_t   = r_t + γ·V(s_{t+1})·(1−done_t) − V(s_t)
A_t   = δ_t + γ·λ·(1−done_t)·A_{t+1}
R_t   = A_t + V(s_t)
```

λ = 0.95 balances Critic bias vs. long-horizon credit for multi-step architectural moves; γ = 0.99.

## PPO update (`rl/update.ppo_update`)

Clipped surrogate, `ppo_epochs` epochs of minibatch SGD:

```
ratio = exp(logπ_new − logπ_old)
L_clip = −E[min(ratio·Â, clip(ratio, 1−ε, 1+ε)·Â)]      ε = 0.2
L = L_clip + c_v·MSE(V, R) − c_e·entropy
```

Advantages normalised; gradient norm clipped to `max_grad_norm`. The ε-clip is the **trust region**
that keeps graph re-organisation gradual and prevents policy collapse. Diagnostics: policy/value
loss, entropy, approximate KL, clip-fraction.

## Training loop (`rl/ppo.PPOTrainer.train`)

For `total_iterations`: collect a `rollout_steps` on-policy rollout (reset with `perturb` at episode
ends) → GAE → normalise advantages → `ppo_update` → log history. Checkpoint to
`results/checkpoints/policy.pt`.

## Evaluation as search (`rl/evaluate`)

`rollout_metrics` runs the policy from the **true file architecture** and keeps the best partition
visited (by modularity). `search_best_partition` does one greedy + N stochastic restarts and returns
the global best — the standard deployment of a learned local-search heuristic.

## Hyper-parameters (`config/ppo.json`)

γ = 0.99, λ = 0.95, ε = 0.2, value_coef = 0.5, entropy_coef = 0.01, max_grad_norm = 0.5,
lr = 3e-4, hidden = 64, ppo_epochs = 4, minibatch = 64, rollout_steps = 256, iterations = 60.

## Acceptance

- Mean episode return improves over training; clip-fraction/KL stay low (in trust region).
- After-partition ≥ before on modularity, cohesion, coupling.
- Unit-tested: GAE against hand-computed values; one update step reduces a fixed surrogate loss;
  network output shapes; deterministic given a seed.
