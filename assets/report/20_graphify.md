---

## Stage 1 (cont.) — GRAPHIFY static analysis engine

GRAPHIFY (`src/graphrl/graphify/`) is a two-pass AST analyser. It is deliberately
dependency-light (Python's built-in `ast`) so it can run on any checkout offline.

**Pass 1 — collection** (`collector.py`): each file is parsed; module, class and
function/method **vertices** are emitted with their `loc`, McCabe `cyclomatic` complexity and
source location. Structural `contains` edges (module→member, class→method) and raw import
statements are recorded, and each function body is stashed as a *scope* for pass 2.

**Pass 2 — resolution** (`resolver.py` + `symbols.py`): a global `SymbolIndex` resolves callee
names to vertices with a pragmatic precedence — exact `self.method` in the same class → a
same-module definition → any same-named definition. This yields **call** edges; un-called name
loads become **reference** edges; relative imports (`from ..config import X`) are resolved by
package arithmetic into **import** edges. Parallel edges are aggregated by `(source, target,
kind)` so repeated calls accumulate weight.

Edges are weighted (call = 2.0, import = 1.0, reference = 1.0, contains = 0.5) — call coupling
is the strongest signal, so the modularity objective prefers to keep call-coupled code together.

### Resulting graph

| Quantity | Value |
| --- | --- |
| Source files analysed | %%file_count%% |
| Vertices (V) | %%n_nodes%% (modules %%n_modules_nodes%%, classes %%n_classes%%, functions %%n_functions%%) |
| Edges (E) | %%edge_count%% |
| Movable members (functions + classes) | %%members%% |

The graph is persisted to `data/graph.json` and is the single artefact every later stage
consumes. The dense, internally-coupled core (`skill_loader`, `skillhub`, `tools`) stands out
immediately from the loosely-coupled catalog skills — most catalog scripts call only external
libraries, so they form near-isolated satellites around the engine.
