# TODO — Granular Task List

Status legend: `[x]` done · `[ ]` not started · `[~]` in progress. Priority: **P0** critical,
**P1** important, **P2** nice-to-have. Definition of Done (DoD) noted per group. Tasks are
decomposed to function/test granularity (smaller tasks → higher-quality AI output).

> Note on volume: the course guideline suggests ~800 micro-tasks. To keep this list reviewable it
> is decomposed to **per-function / per-test** granularity and grouped by milestone; each checkbox
> below corresponds to one unit of work with an implicit DoD of "implemented + ruff-clean + tested".

## M1 — Scaffold, config, standards, docs · DoD: `uv sync` works, ruff clean

- [x] P0 Create `pyproject.toml` (uv, deps, scripts, ruff, pytest, coverage config)
- [x] P0 Configure ruff (`py310`, line-length 100, D/E/F/I/UP/B/SIM/N/C4)
- [x] P0 Configure pytest + coverage (`fail_under = 85`, src path)
- [x] P0 `.gitignore` (secrets, caches, external/, checkpoints)
- [x] P0 `.env-example` with dummy GITHUB_TOKEN / ANTHROPIC_API_KEY
- [x] P0 `src/graphrl/__init__.py` exposing version
- [x] P0 `shared/version.py` (single source of truth, 1.0.0)
- [x] P0 `constants.py` (node/edge kinds, frontmatter markers, FEATURE_COLUMNS, EPS, CHARS_PER_TOKEN)
- [x] P0 `shared/config.py` (project_root, load_config cache, resolve_path, clear cache)
- [x] P0 `shared/logging_setup.py` (configure_logging idempotent, get_logger)
- [x] P0 `shared/gatekeeper.py` (ApiGatekeeper: throttle, retry/backoff, queue)
- [x] P0 `config/paths.json`, `graphify.json`, `env.json`, `ppo.json`, `rate_limits.json`
- [x] P0 Sub-package `__init__.py` for graphify/obsidian/env/rl/metrics/sdk/cli/report/viz/shared
- [x] P1 `docs/PRD.md`, `docs/PLAN.md` (C4 + ADRs), `docs/TODO.md`
- [x] P1 `docs/PRD_graphify.md`, `docs/PRD_mdp_env.md`, `docs/PRD_ppo_gae.md`

## M2 — GRAPHIFY + metrics + Obsidian · DoD: graph.json + vault produced, tests pass

- [x] P0 `graphify/models.py` Node/Edge/CodeGraph (as_dict, to/from_dict, save/load, to_networkx)
- [x] P0 `graphify/complexity.py` cyclomatic_complexity + lines_of_code
- [x] P0 `graphify/collector.py` collect_module + class/function/import collectors + scopes
- [x] P0 `graphify/symbols.py` SymbolIndex.build + resolve precedence
- [x] P0 `graphify/resolver.py` relative-import resolution, callee extraction, scope edges
- [x] P0 `graphify/analyzer.py` discover_files, path_to_module, GraphifyAnalyzer.analyze
- [x] P0 `metrics/partition.py` MemberGraph.from_code_graph (adjacency, home, loc, cyclo)
- [x] P0 `metrics/architecture.py` modularity, cohesion, coupling, coupling_ratio, summarize
- [x] P0 `metrics/centrality.py` weighted_degree, degree_centrality, betweenness_centrality
- [x] P0 `obsidian/note.py` frontmatter + wikilink rendering
- [x] P0 `obsidian/vault.py` VaultExporter (titles, out-edges, folders, indexes, overview)
- [x] P1 Smoke-test GRAPHIFY on real repo (node/edge counts, cross-module edges)
- [x] P1 Smoke-test metrics on home partition (Q, cohesion, coupling, betweenness hubs)
- [x] P1 Oracle check (Louvain/greedy ceiling) to confirm optimization headroom

## M3 — Custom MDP env · DoD: reset/step works, greedy reduces coupling

- [x] P0 `env/neighborhood.py` community incident weights, intra_fraction, rank neighbours
- [x] P0 `env/skill_groups.py` skill-group ids (catalog co-location invariant)
- [x] P0 `env/features.py` StaticFeatures, focal_dynamic, focal_feature_row, feature_matrix (X)
- [x] P0 `env/observation.py` 21-dim egocentric observation builder
- [x] P0 `env/actions.py` 6 actions + canonicalize + validity
- [x] P0 `env/reward.py` RewardWeights + step_reward (αΔMod+βΔCoh−γΔCoup−penalties)
- [x] P0 `env/remodularize_env.py` reset/step, focal sampling, perturbation, violations
- [x] P1 Tune cohesion definition to internal-edge ratio (avoid modularity conflict)
- [x] P1 Calibrate reward weights (modularity-dominant) to avoid merge-collapse

## M4 — PPO + GAE · DoD: training improves return, after ≥ before

- [x] P0 `rl/networks.py` ActorCritic (trunk, heads, act/act_greedy/evaluate, init)
- [x] P0 `rl/gae.py` compute_gae backward recursion
- [x] P0 `rl/rollout.py` Rollout dataclass + collect_rollout (reset-on-done, bootstrap)
- [x] P0 `rl/update.py` PPOHyperParams, UpdateStats, ppo_update (clip, value, entropy, KL)
- [x] P0 `rl/ppo.py` PPOTrainer (init, train loop, batch, logging, save)
- [x] P0 `rl/evaluate.py` rollout_metrics (best-partition) + search_best_partition (restarts)
- [x] P1 Validate end-to-end training + eval beats baseline on all 3 metrics

## M5 — SDK/CLI, figures, bug + token analysis · DoD: `graphrl all` runs

- [x] P0 `sdk/partitions.py` name mappings (home, member home, member partition)
- [x] P0 `sdk/oracle.py` member_to_nx, louvain_partition, greedy_partition
- [x] P0 `sdk/tokens.py` estimate_tokens, split_frontmatter, source_tokens, skill_tier_tokens
- [x] P0 `sdk/bugs.py` duplication, bottlenecks, god-modules, coupling hot-spots, detect_bugs
- [x] P0 `sdk/facade.py` GraphRLSDK (all stage methods)
- [x] P0 `sdk/figures.py` generate_figures (before/after/training/comparison/trajectory)
- [x] P0 `sdk/results.py` _improvements, assemble_results, save_results
- [x] P0 `sdk/pipeline.py` run_full_pipeline orchestration
- [x] P0 `viz/network.py` build_nx, compute_layout, draw_member_graph
- [x] P0 `viz/curves.py` training curves, metric comparison, eval trajectory
- [x] P0 `cli/main.py` argparse subcommands (all/graphify/vault/train/tokens)

## M6 — Report, tests, quality gates · DoD: ruff clean, coverage ≥85%

- [x] P0 `report/tables.py` metric/duplication/bottleneck/god-module/coupling/token tables
- [x] P0 `report/context.py` build_context (metrics, config, tokens, figures, tables)
- [x] P0 `report/builder.py` render_readme (template substitution)
- [x] P0 `assets/report/*.md` 10 narrative section templates
- [x] P0 Run full pipeline → results.json, figures, vaults, README
- [ ] P0 Unit tests: graphify (models, complexity, collector, resolver, symbols, analyzer)
- [ ] P0 Unit tests: metrics (architecture, centrality, partition)
- [ ] P0 Unit tests: env (actions, reward, neighborhood, features, skill_groups, env)
- [ ] P0 Unit tests: rl (gae, networks, update, rollout, evaluate)
- [ ] P0 Unit tests: sdk/report/shared (tokens, bugs, oracle, gatekeeper, config, tables)
- [ ] P0 Integration test: graphify → env → short train → evaluate
- [ ] P0 Achieve ≥85% coverage; ruff clean across src + tests
- [ ] P1 `git init`, initial commit, push to public GitHub repo
- [ ] P2 Optional: longer training run / hyper-parameter sweep for stronger results
