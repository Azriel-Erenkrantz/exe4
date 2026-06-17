# PRD — GraphRL: RL Remodularization of the PythonClaw Skills Module

**Course:** BIU Reinforcement Learning (Dr. Yoram Segal) · **Assignment 04** · Version 1.0.0

## 1. Overview & context

Software systems are easier to reason about as **topological graphs** than as linear text. This
project reverse-engineers the **Skills** subsystem of the open-source
[`ericwang915/PythonClaw`](https://github.com/ericwang915/PythonClaw) agent platform, represents
it as a directed weighted dependency graph (**GRAPHIFY**), renders it in **Obsidian**, and trains
a **Deep-RL (PPO + GAE)** agent to perform structural refactorings that improve **cohesion** and
reduce **coupling**, while exposing structural bugs.

## 2. Target audience

RL course graders; software-architecture practitioners interested in search-based remodularization;
engineers studying the Agent-Skills progressive-disclosure pattern.

## 3. Goals, KPIs & acceptance criteria

| Goal | KPI / acceptance criterion |
| --- | --- |
| Extract a faithful dependency graph | GRAPHIFY runs on the real repo, emits `graph.json`, ≥200 vertices |
| Obsidian knowledge base | A Markdown vault with frontmatter + wikilinks opens in Obsidian Graph View |
| Custom MDP (no Gymnasium) | `reset`/`step` env handling variable module count; X ∈ R^{|V|×D} + adjacency |
| Working PPO + GAE | Custom loop with ε-clip = 0.2, λ = 0.95; training history recorded |
| Architecture improvement | After ≥ Before on modularity **and** cohesion **and** coupling |
| Bug report | ≥2 architectural smells detected programmatically |
| Token/resource analysis | Estimated input tokens + L1/L2/L3 tier accounting |
| Standards | Ruff clean; ≥85% test coverage; ≤150 lines/file; uv-managed |

## 4. Functional requirements

1. **FR1 — Clone & scope:** clone PythonClaw; restrict analysis to the Skills module roots
   (`skill_loader`, `skillhub`, `tools`, `utils`, `templates/skills`).
2. **FR2 — GRAPHIFY:** AST analysis → modules/classes/functions vertices; call/import/reference/
   contains edges; weighted; persisted as JSON.
3. **FR3 — Metrics:** modularity (Newman Q), cohesion (internal-edge ratio), coupling, degree
   centrality (fast/per-step), betweenness (slow/start-end only).
4. **FR4 — Obsidian export:** one note per vertex with frontmatter + wikilinks; before/after vaults.
5. **FR5 — MDP env:** adjacency + feature matrix X; focal-node egocentric observation; 6 actions
   (stay / join×3 / split / merge); reward R = αΔMod + βΔCoh − γΔCoup − penalties.
6. **FR6 — PPO+GAE:** custom training loop; clipping; GAE; checkpointing; evaluation as search.
7. **FR7 — Oracle baselines:** Louvain & greedy modularity as the ceiling.
8. **FR8 — Bug detection:** duplication, bottleneck, god-module, coupling hot-spot detectors.
9. **FR9 — Token analysis:** source-token estimate + L1/L2/L3 progressive-disclosure tiers.
10. **FR10 — Report:** generate `README.md` from `results.json` + Markdown templates.

## 5. Non-functional requirements

- **NFR1** Offline-first; only Stage-1 clone needs network (via ApiGatekeeper).
- **NFR2** Deterministic given a seed; reproducible figures/metrics.
- **NFR3** Standards: uv, ruff-clean, ≥85% coverage, ≤150 lines/file, SDK layering, config-driven.
- **NFR4** CPU-only; full pipeline completes in minutes on a laptop.

## 6. User stories

- *As a grader*, I run `uv run graphrl all` and get a README with before/after graphs, metric
  tables, a bug report and token analysis.
- *As an architect*, I open `vault/before` and `vault/after` in Obsidian and see the topology change.
- *As a researcher*, I tune `config/*.json` (reward weights, PPO hyper-params) and re-run.

## 7. Assumptions, constraints, out-of-scope

- **Assumptions:** Python 3.10+; the subject repo parses cleanly; ~4 chars/token heuristic is acceptable.
- **Constraints:** no Gymnasium; ≤150 lines/file; libraries limited to numpy/networkx/torch/matplotlib/pyyaml.
- **Out-of-scope:** automatically *rewriting* the PythonClaw source; semantic (LLM) edge inference;
  GUI; multi-repo portfolios.

## 8. Timeline & milestones

| Milestone | Deliverable |
| --- | --- |
| M1 | Scaffold, config, standards, docs (PRD/PLAN/TODO) |
| M2 | GRAPHIFY + metrics + Obsidian export |
| M3 | Custom MDP env + reward |
| M4 | PPO + GAE training loop + evaluation |
| M5 | SDK/CLI, figures, bug + token analysis |
| M6 | Report generation, tests ≥85%, ruff clean |
