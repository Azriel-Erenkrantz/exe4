---

## Metric & Ablation Analysis

### Headline metrics (before → after → oracle)

%%metric_table%%

![Metric comparison](%%fig_metric_comparison%%)

The agent moves the production architecture from Q = %%mod_before%% to **Q = %%mod_after%%**
(%%mod_delta%%, %%mod_pct%%%), lifts cohesion by %%coh_delta%%, and cuts boundary coupling from
%%coup_before%% to **%%coup_after%%** weight units (**−%%coup_reduction_pct%%%**). Measured against
the Louvain modularity ceiling (Q = %%oracle_ceiling%%), the learned policy captures
**%%headroom_pct%%%** of the available modularity headroom while — unlike the unconstrained
oracle — respecting the skill-loading co-location invariant.

### The search trajectory

![Evaluation trajectory](%%fig_eval_trajectory%%)

Starting from the real architecture, the greedy policy climbs modularity and cohesion and drives
coupling down within the first handful of moves (best partition at step %%best_step%%), then the
greedy search saturates — which is exactly why we keep the best partition visited rather than the
final one.

### Ablation observations

The three reward terms and two design choices each pull their weight:

- **Modularity dominance (α ≫ β, γ).** With cohesion/coupling weighted as heavily as modularity,
  the agent discovers a reward exploit: merge connected components until coupling = 0 and
  internal-ratio cohesion = 1.0, **at the cost of modularity** (Q collapses well below the
  baseline). Re-balancing to α = %%alpha%%, β = %%beta%%, γ = %%gamma_coup%% makes modularity the
  primary driver and removes the collapse — the version reported here.
- **Skill-loading penalty.** Removing it lets the agent scatter a catalog skill's functions across
  modules to chase marginal modularity, breaking the L1/L2/L3 co-location contract. With the
  penalty on, deployable skills stay intact.
- **PPO clipping (ε = %%clip_eps%%).** Removing the clip lets large policy steps spike the KL and
  destabilise training; the clip keeps re-organisation inside the trust region.
- **Best-partition search vs. final state.** Returning the final greedy state (rather than the
  best visited) under-performs because the greedy search over-acts after its initial gains.
