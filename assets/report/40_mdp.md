---

## Stage 2 — Dataset & MDP formulation (no Gymnasium)

Because the **module count changes every step** (split/merge), a fixed Gym `observation_space`
would be a straitjacket. We therefore hand-roll a custom `RemodularizeEnv`
(`src/graphrl/env/`) with a tiny `reset` / `step` contract and a custom training loop.

### State representation

* **Adjacency matrix** `A ∈ R^{|V|×|V|}` — the symmetric weighted member-dependency matrix
  (call + reference edges). Edges are immutable during an episode; only the *partition* changes.
* **Feature matrix** `X ∈ R^{|V|×D}` (D = 8). Columns: `loc`, `cyclomatic`,
  `degree_centrality`, `weighted_degree`, `kind_is_class`, and three partition-dependent
  placement features (`intra_fraction`, `community_size`, `neighbor_communities`).

**Centrality cost discipline (as mandated):** only *fast* metrics enter the per-step state.
`degree_centrality` is O(E); because remodularization never edits edges, it is constant within an
episode and computed once. The expensive **betweenness centrality** (O(V·E)) is computed *only* at
the start/end, for report-time bottleneck identification — never in the hot loop.

### Egocentric observation & action space

The agent never sees the whole |V|-vector (which would fix the input dimension). Each step the
environment presents one **focal** member — sampled with probability proportional to its
*mis-placement* `1 − intra_fraction`, a built-in curriculum — as a fixed-width 21-dim observation
(focal feature row + 4 global metrics + the top-3 candidate destination modules). The policy
chooses one of **6 architectural actions**:

| Action | Effect | Brief's term |
| --- | --- | --- |
| `stay` | leave the unit in place | — |
| `join_top1/2/3` | move it to the k-th most-coupled neighbouring module | **re-wire** |
| `split_isolate` | move it into a brand-new singleton module | **split** |
| `merge_into_top` | fold its whole module into its strongest neighbour | **merge** |

### Reward function

The brief's reward, with calibration weights (α, β, γ) and a structural guard:

```
R_t = α·ΔModularity + β·ΔCohesion − γ·ΔCoupling_ratio
      − loading_penalty·(skill-split violations) − step_penalty − invalid_penalty
```

with **α = %%alpha%%, β = %%beta%%, γ = %%gamma_coup%%** and a metric-delta scale of %%reward_scale%%.
Per-step deltas telescope to the total episode improvement, giving clean credit assignment.
The **skill-loading penalty** is the brief's requested *structural punishment that prevents the
agent from violating the Skills loading logic*: separating a deployable catalog skill's members
(its `SKILL.md` + scripts) is penalised, while the engine core (`skill_loader`, `skillhub`,
`tools`) carries no such constraint and is free to be refactored. Episodes run for %%max_steps%%
steps; modularity is the dominant term so the agent cannot trivially game cohesion/coupling by
merging everything into one module (which collapses Q via the degree null model).
