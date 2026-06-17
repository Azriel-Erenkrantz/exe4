"""Immutable project constants.

Only values that are *conceptually fixed* live here (enumerated kinds, file
markers, numerical guards). Anything an experimenter might reasonably tune
(reward weights, learning rates, paths) lives in ``config/*.json`` instead —
that split is mandated by the course coding standard.
"""

from __future__ import annotations

from typing import Final

# ── Graph vocabulary ─────────────────────────────────────────────────────────
# The kinds of source entities GRAPHIFY turns into graph vertices.
NODE_MODULE: Final = "module"
NODE_CLASS: Final = "class"
NODE_FUNCTION: Final = "function"
NODE_KINDS: Final = (NODE_MODULE, NODE_CLASS, NODE_FUNCTION)

# The kinds of dependency edges GRAPHIFY draws between vertices.
EDGE_IMPORT: Final = "import"      # module A imports module B
EDGE_CALL: Final = "call"          # function A calls function/ctor B
EDGE_CONTAINS: Final = "contains"  # module/class lexically contains member
EDGE_REFERENCE: Final = "reference"  # name reference without a resolved call
EDGE_KINDS: Final = (EDGE_IMPORT, EDGE_CALL, EDGE_CONTAINS, EDGE_REFERENCE)

# ── Markdown / Obsidian ──────────────────────────────────────────────────────
FRONTMATTER_DELIM: Final = "---"
WIKILINK_OPEN: Final = "[["
WIKILINK_CLOSE: Final = "]]"

# ── Feature-matrix column order (X ∈ R^{|V|×D}) ──────────────────────────────
# Kept fixed so saved checkpoints stay comparable across runs. Only *fast*
# metrics belong here; heavy ones (betweenness) are measured at start/end only.
# The last three are partition-dependent and recomputed every MDP step; all are
# O(degree)/O(n) cheap — betweenness is deliberately absent from the hot loop.
FEATURE_COLUMNS: Final = (
    "loc",                  # lines of code (log-normalised)
    "cyclomatic",           # McCabe cyclomatic complexity (log-normalised)
    "degree_centrality",    # fast normalised weighted degree, per-step
    "weighted_degree",      # raw weighted degree (normalised)
    "kind_is_class",        # 1 for class nodes, 0 for functions
    "intra_fraction",       # share of incident weight inside own module (dynamic)
    "community_size",       # size of own module / n (dynamic)
    "neighbor_communities",  # distinct modules this node touches / n (dynamic)
)
FEATURE_DIM: Final = len(FEATURE_COLUMNS)

# ── Numerical guards ─────────────────────────────────────────────────────────
EPS: Final = 1e-9  # avoids divide-by-zero in modularity / cohesion ratios

# ── Token estimation (Stage 4) ───────────────────────────────────────────────
# Heuristic: GPT/Claude BPE averages ~4 characters per token for English+code.
CHARS_PER_TOKEN: Final = 4.0
