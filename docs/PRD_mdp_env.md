# PRD (Mechanism) — Remodularization MDP Environment

Version 1.0.0. Custom environment — **no Gymnasium**.

## MDP definition

- **State `s_t`**: the member graph (fixed adjacency `A`, features) + the current partition `p_t`
  (community label per member) + the env-selected focal member.
- **Action `a_t`**: one of 6 discrete architectural manipulations applied to the focal member.
- **Transition**: apply action → re-canonicalise partition labels → env samples the next focal
  member (stochastic, mis-placement-biased) → next state.
- **Reward `r_t`**: shaped architecture-metric delta (below).
- **Horizon**: `max_steps` (config); episodic.

## State representation

- **Adjacency `A ∈ R^{|V|×|V|}`** — symmetric weighted member dependency matrix (call + reference).
- **Feature matrix `X ∈ R^{|V|×D}`**, D = 8 columns (FEATURE_COLUMNS): `loc`, `cyclomatic`,
  `degree_centrality`, `weighted_degree`, `kind_is_class`, `intra_fraction`, `community_size`,
  `neighbor_communities`. Static columns computed once (edges immutable); placement columns per step.
- **Observation (policy input)**: 21-dim egocentric vector = focal feature row (8) + global metrics
  (4: modularity, cohesion, coupling_ratio, #modules/n) + top-3 neighbour-module context (9).

## Cost discipline (mandated)

Only fast metrics in the per-step state: `degree_centrality` (O(E), constant within an episode
since edges don't change) and O(n) placement features. **Betweenness centrality** (O(V·E)) is
computed only at episode start/end for reporting — never per step.

## Action space

`stay`, `join_top1/2/3` (re-wire to the k-th most-coupled neighbour module), `split_isolate`
(new singleton module), `merge_into_top` (fold module into strongest neighbour). Invalid actions
(e.g. ISOLATE past `max_modules`, JOIN with too few neighbours) are no-ops with a small penalty.

## Reward

```
R_t = scale·(α·ΔModularity + β·ΔCohesion − γ·ΔCoupling_ratio)
      − loading_penalty·violations − step_penalty − invalid_penalty·[invalid]
```

- **Metrics:** Newman modularity Q; cohesion = size-weighted mean internal-edge ratio; coupling_ratio
  = inter/total edge weight. Deltas telescope to total episode improvement.
- **Structural penalty (skill-loading invariant):** members of the same deployable catalog skill
  (`templates/skills/<cat>/<skill>/`) must stay co-located; separating them is penalised. Engine-core
  modules carry no constraint.
- **Calibration:** α = 1.0, β = 0.15, γ = 0.2, scale = 50 (config/env.json) — modularity-dominant to
  avoid the merge-everything reward exploit.

## Focal-node curriculum

Each step the env samples the focal member with probability ∝ `1 − intra_fraction` (+ε), focusing
learning on the most mis-placed units — a built-in curriculum requiring no external schedule.

## Acceptance

- `reset`/`step` contract; variable module count; deterministic given a seed.
- Greedy "join strongest neighbour" measurably reduces coupling (sanity test).
- Unit-tested: actions (incl. invalid), reward sign, skill-violation counting, observation shape.
