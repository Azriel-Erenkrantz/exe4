# PLAN — Architecture (C4) & Design Decisions

Version 1.0.0. Diagrams use Mermaid (rendered by GitHub/Obsidian).

## C4 Level 1 — System Context

```mermaid
graph LR
    User[RL course user] -->|uv run graphrl all| GraphRL[GraphRL pipeline]
    GraphRL -->|clones & reads| PythonClaw[(PythonClaw repo<br/>Skills module)]
    GraphRL -->|writes vault| Obsidian[Obsidian Graph View]
    GraphRL -->|writes| Artifacts[(graph.json · results.json<br/>figures · README)]
```

## C4 Level 2 — Containers

```mermaid
graph TD
    CLI[CLI shell<br/>graphrl.cli] --> SDK[SDK facade<br/>graphrl.sdk]
    SDK --> GRAPHIFY[GRAPHIFY<br/>graphify/]
    SDK --> METRICS[Metrics<br/>metrics/]
    SDK --> ENV[MDP env<br/>env/]
    SDK --> RL[PPO+GAE<br/>rl/]
    SDK --> OBS[Obsidian export<br/>obsidian/]
    SDK --> VIZ[Figures<br/>viz/]
    SDK --> REPORT[Report<br/>report/]
    SDK --> SHARED[Shared<br/>config · logging · gatekeeper]
    GRAPHIFY --> DATA[(graph.json)]
    RL --> CKPT[(policy.pt)]
    REPORT --> README[(README.md)]
```

## C4 Level 3 — Components (data flow)

```mermaid
graph LR
    src[Skills .py] --> collector --> symbols --> resolver --> CodeGraph
    CodeGraph --> MemberGraph
    MemberGraph --> RemodularizeEnv
    RemodularizeEnv --> rollout --> GAE --> ppo_update --> ActorCritic
    ActorCritic --> evaluate --> after_partition
    CodeGraph --> VaultExporter
    MemberGraph --> oracle[Louvain/Greedy]
    after_partition & oracle --> results.json --> README
```

## Module breakdown

| Package | Responsibility |
| --- | --- |
| `graphify/` | `models` (Node/Edge/CodeGraph), `complexity`, `collector`, `symbols`, `resolver`, `analyzer` |
| `metrics/` | `architecture` (Q/cohesion/coupling), `centrality`, `partition` (MemberGraph) |
| `env/` | `features`, `neighborhood`, `actions`, `reward`, `skill_groups`, `observation`, `remodularize_env` |
| `rl/` | `networks`, `gae`, `rollout`, `update`, `ppo`, `evaluate` |
| `obsidian/` | `note`, `vault` |
| `sdk/` | `facade`, `pipeline`, `oracle`, `bugs`, `tokens`, `figures`, `results`, `partitions` |
| `report/` | `tables`, `context`, `builder` |
| `viz/` | `network`, `curves` |
| `shared/` | `config`, `logging_setup`, `gatekeeper`, `version` |

## Architectural Decision Records (ADRs)

- **ADR-1 — No Gymnasium; custom env.** Module count changes per step (split/merge), so a fixed
  Gym space is wrong. *Trade-off:* lose the Gym ecosystem; gain a faithful variable-structure MDP.
- **ADR-2 — Egocentric focal-node observation.** Fixed 21-dim view of one focal member instead of a
  whole-graph state. *Trade-off:* policy is a local operator (plateaus below global optimum) but
  handles any graph size with a tiny MLP and a fixed action space.
- **ADR-3 — Function/class granularity; modules = communities.** Movable units are members; the
  partition is the architecture. *Trade-off:* class-method co-location is not hard-enforced, but the
  dependency reward clusters them naturally; skill co-location is enforced via penalty.
- **ADR-4 — Modularity-dominant reward.** α ≫ β, γ. *Trade-off:* cohesion/coupling are shaping, not
  objectives, preventing the merge-everything reward exploit.
- **ADR-5 — Policy as search operator.** Keep the best partition over greedy + stochastic restarts.
  *Trade-off:* not a single deterministic output, but matches search-based remodularization practice
  and guarantees after ≥ before.
- **ADR-6 — Custom PPO (no SB3/RLlib).** Permitted by the brief; clearer pedagogy and full control of
  the variable-structure loop. *Trade-off:* less battle-tested than a library; mitigated by tests.

## API contracts & schemas

- **`graph.json`** — `{meta, nodes:[{id,kind,name,qualname,module,file,lineno,loc,cyclomatic}],
  edges:[{source,target,kind,weight}]}`.
- **SDK** — `GraphRLSDK`: `build_graph()→CodeGraph`, `member_graph(g)→MemberGraph`,
  `make_env(mg)→RemodularizeEnv`, `train(env)→PPOTrainer`, `evaluate(env,trainer)→(partition,traj,
  step)`, `oracle(mg)→{name:partition}`, `token_report()→dict`, `export_*_vault(...)→stats`.
- **Env** — `reset(perturb)→obs`, `step(action)→(obs,reward,done,info)`, attrs `obs_dim`,
  `action_dim`.
- **`results.json`** — version, graph stats, metrics{before,after,louvain,greedy}, improvements,
  training history, bottlenecks, bugs, tokens, vaults, figures.
