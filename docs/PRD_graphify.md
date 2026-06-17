# PRD (Mechanism) — GRAPHIFY Static Analysis Engine

Version 1.0.0.

## Purpose

Convert a Python source tree into a directed, weighted dependency graph **G = (V, E)** that every
downstream stage (Obsidian, metrics, RL) consumes — the "evidence layer" of the architecture.

## Vertices (V)

| Kind | Source construct | Key attributes |
| --- | --- | --- |
| `module` | a `.py` file | `loc`, `cyclomatic`, dotted `module` name |
| `class` | `class X:` | `loc`, `cyclomatic`, `qualname = module.X` |
| `function` | `def`/`async def`, methods | `loc`, `cyclomatic`, `qualname = module.[Class.]f` |

Node id scheme: `mod:<module>`, `cls:<module>.<Class>`, `fn:<module>.<dotted>` (stable & unique).

## Edges (E) and weights

| Kind | Meaning | Weight |
| --- | --- | --- |
| `call` | resolved function/ctor call | 2.0 |
| `import` | internal module import (relative resolved) | 1.0 |
| `reference` | name load of a known definition (non-call) | 1.0 |
| `contains` | module→member, class→method | 0.5 |

Parallel edges aggregate by `(source, target, kind)` (weights sum).

## Algorithm (two passes)

1. **Collection** (`collector.collect_module`): parse AST, emit vertices + `contains` edges,
   record imports, stash function scopes. Complexity via `complexity.cyclomatic_complexity`
   (decision-point count + 1) and `lines_of_code` (non-blank span).
2. **Resolution** (`resolver.resolve_edges` + `symbols.SymbolIndex`): for each scope, walk `Call`
   nodes → resolve callee by precedence (self-method → same-module → any same-name); walk `Name`
   loads → `reference` edges; resolve relative imports via package arithmetic.

## Resolution heuristic & its limits

Python call resolution is undecidable (dynamic dispatch, `getattr`, monkey-patching). GRAPHIFY uses
a sound-ish, name-based approximation. False edges are possible when names collide across modules;
missed edges occur for fully dynamic dispatch. This is acceptable: we optimise the *architectural*
coupling, which is dominated by direct, statically-visible calls.

## Inputs / outputs

- **Input:** `config/paths.json:skills_module_roots`, `config/graphify.json` (weights, filters).
- **Output:** `data/graph.json` (see schema in PLAN.md).

## Acceptance

- Runs on the real PythonClaw Skills module without crashing (syntax-error files skipped).
- ≥200 vertices, deterministic output, ruff-clean, unit-tested (collector, resolver, complexity).
