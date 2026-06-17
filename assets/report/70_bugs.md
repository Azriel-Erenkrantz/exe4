---

## Bug Report — architectural failures exposed by reverse engineering

The brief asks for **at least two** structural bugs the reverse-engineering surfaced. All findings
below are *detected programmatically* by `src/graphrl/sdk/bugs.py` from the graph — not asserted.

### Bug #1 — Copy-paste sync/async duplication (DRY violation) in `skillhub`

%%duplication_table%%

`skillhub.py` maintains a parallel **async twin for almost every sync function**
(`search`/`search_async`, `browse`/`browse_async`, `verify_api`/`verify_api_async`,
`install_skill`/`install_skill_async`, `_api_get`/`_api_get_async`,
`_download_skill_zip`/`_download_skill_zip_async`). The `endpoint_map` dictionary is copy-pasted
verbatim between `browse` and `browse_async`. This is a maintenance hazard: a registry endpoint
change must be edited in two places or the async path silently rots. **The RL agent independently
corroborates this smell** — its optimised partition separates the sync and async families into
distinct communities (they form two weakly-connected clusters around `_api_get` vs.
`_api_get_async`), which is the graph-level fingerprint of duplicated-but-divergent logic. The
clean fix is a single transport helper parameterised by an async flag (or an `httpx`-only client),
collapsing ~6 twin pairs.

### Bug #2 — Single-point coupling bottleneck (`_api_get` / SSL helper)

%%bottleneck_table%%

Betweenness centrality flags a handful of nodes that sit on a disproportionate share of dependency
paths. The ClawHub request gateway and the `_get_ssl_ctx` helper are **single points of coupling**:
every marketplace operation funnels through them, so any change to request handling, auth, or TLS
ripples across the whole `skillhub` surface. This is the structural bottleneck the brief asks us to
identify; isolating it behind a narrow interface would localise the blast radius.

### Bug #3 — God-modules (mixed responsibilities, low cohesion)

%%god_module_table%%

These files concentrate an outsized number of members with heterogeneous responsibilities (e.g.
`tools.py` mixes many unrelated tool implementations). They are prime split candidates — and indeed
the agent tends to fragment them along their internal call clusters.

### Bug #4 — Cross-module coupling hot-spots

%%coupling_table%%

The heaviest boundary-crossing edge weights mark where the file decomposition disagrees with the
actual call structure — the exact edges the agent relocates to cut coupling by
−%%coup_reduction_pct%%%.
