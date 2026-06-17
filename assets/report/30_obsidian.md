---

## Stage 1 (cont.) — Obsidian vault & the *before / after* graph

GRAPHIFY's graph is exported to an **Obsidian** vault (`src/graphrl/obsidian/`): one Markdown
note per vertex, a YAML frontmatter block (type / module / community / LOC / complexity), and
`[[wikilinks]]` for every outgoing dependency. Opening `vault/full/` in Obsidian and pressing
**Graph View** renders the live topology; notes are foldered by module so the view is coloured by
community. Three vaults are produced:

- `vault/full/` — the complete graph (all node and edge kinds).
- `vault/before/` — member graph foldered by **file-based** module (the current architecture).
- `vault/after/` — member graph foldered by the **RL-optimised** module assignment.

Each subsection below pairs the **live Obsidian Graph-View screenshot** (the actual vault opened
in Obsidian) with a matplotlib render of the same member dependency graph. The matplotlib renders
share **one spring layout** across before/after, so every difference there is attributable solely
to the re-colouring (re-modularization).

### "Before" — the current architecture

*Obsidian Graph View of `vault/before/` — the left panel lists the original file-based skills
(`analyze`, `convert_pdf`, `gh`, …):*

![Before — Obsidian Graph View of the file-based vault](assets/screenshots/obsidian_before.png)

*Matplotlib render of the same member dependency graph (coloured by file module):*

![Before — file-based modules](%%fig_graph_before%%)

What we learn from this graph (Newman Q = %%mod_before%%, %%mods_before%% modules, coupling
= %%coup_before%%): a tightly-knit engine core surrounded by satellite skill clusters. Betweenness
centrality (computed once — edges are partition-invariant) pinpoints the **bottleneck nodes** that
sit on the most dependency paths:

%%bottleneck_table%%

These hubs (notably the ClawHub `_api_get` request gateway and the SSL-context helper) are
single points through which most marketplace traffic flows — the structural bottleneck the brief
asks us to identify.

### "After" — the RL-optimised architecture

*Obsidian Graph View of `vault/after/` — the left panel now lists the agent's re-derived modules
(`module_00 … module_29`):*

![After — Obsidian Graph View of the RL-optimized vault](assets/screenshots/obsidian_after.png)

*Matplotlib render of the same member dependency graph (coloured by RL module):*

![After — RL-optimized modules](%%fig_graph_after%%)

After remodularization (Q = %%mod_after%%, %%mods_after%% modules, coupling = %%coup_after%%): the
boundary-crossing functions have been pulled into the module they actually couple to, and the
duplicated sync/async ClawHub families are separated into distinct communities. The topology is
visibly cleaner — fewer long inter-cluster edges — which is precisely the −%%coup_reduction_pct%%%
coupling reduction quantified in Stage 3.
