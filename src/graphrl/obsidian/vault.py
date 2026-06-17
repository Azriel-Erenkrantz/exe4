"""Export a CodeGraph (+ partition) as a browsable Obsidian vault.

One Markdown note per node, foldered by community so Obsidian's Graph View
colours nodes by module — which is what makes the *before* (file partition) and
*after* (agent partition) vaults visually tell the remodularization story. A
per-community index note (a "map of content") links its members so isolated
nodes still appear in the graph.
"""

from __future__ import annotations

import re
import shutil
from pathlib import Path

from graphrl.graphify.models import CodeGraph
from graphrl.obsidian.note import render_note

_ILLEGAL = re.compile(r'[<>:"/\\|?*]')


def _safe(name: str) -> str:
    """Sanitise a string into a filesystem-safe note/folder name."""
    return _ILLEGAL.sub("_", name).strip() or "node"


class VaultExporter:
    """Render a graph to an Obsidian vault, grouping notes by partition."""

    def __init__(self, graph: CodeGraph) -> None:
        """Index the graph and assign each node a unique, link-safe note title."""
        self.graph = graph
        self.title_of: dict[str, str] = {}
        for node in graph.nodes.values():
            title = node.qualname or node.id
            while title in self.title_of.values():
                title += "_"
            self.title_of[node.id] = title

    def _out_edges(self, kinds: tuple[str, ...] | None) -> dict[str, list[tuple[str, str, float]]]:
        """Map each node id to its outgoing edges (optionally filtered by kind)."""
        out: dict[str, list[tuple[str, str, float]]] = {}
        for edge in self.graph.edges:
            if kinds is not None and edge.kind not in kinds:
                continue
            out.setdefault(edge.source, []).append((edge.target, edge.kind, edge.weight))
        return out

    def export(
        self,
        partition: dict[str, str],
        vault_dir: str | Path,
        *,
        include_kinds: tuple[str, ...] | None = None,
        include_edge_kinds: tuple[str, ...] | None = None,
        overview_title: str = "GraphRL Vault",
    ) -> dict[str, int]:
        """Write the vault; return ``{"notes": n, "communities": k}``."""
        root = Path(vault_dir)
        if root.exists():
            shutil.rmtree(root)
        root.mkdir(parents=True, exist_ok=True)

        out_edges = self._out_edges(include_edge_kinds)
        members: dict[str, list[str]] = {}
        for node in self.graph.nodes.values():
            if include_kinds is not None and node.kind not in include_kinds:
                continue
            community = partition.get(node.id, node.module)
            folder = root / _safe(community)
            folder.mkdir(parents=True, exist_ok=True)
            title = self.title_of[node.id]
            text = render_note(node, community, out_edges.get(node.id, []), self.title_of)
            (folder / f"{_safe(title)}.md").write_text(text, encoding="utf-8")
            members.setdefault(community, []).append(title)

        self._write_indexes(root, members, overview_title)
        return {"notes": sum(len(v) for v in members.values()), "communities": len(members)}

    def _write_indexes(self, root: Path, members: dict[str, list[str]], title: str) -> None:
        """Write a per-community index note plus a top-level overview."""
        overview = [f"# {title}", "", f"Communities: **{len(members)}**", ""]
        for community in sorted(members):
            overview.append(f"- [[_index_{_safe(community)}]] ({len(members[community])} notes)")
            lines = [f"# {community}", "", f"Members: **{len(members[community])}**", ""]
            lines += [f"- [[{m}]]" for m in sorted(members[community])]
            (root / _safe(community) / f"_index_{_safe(community)}.md").write_text(
                "\n".join(lines) + "\n", encoding="utf-8"
            )
        (root / "_Overview.md").write_text("\n".join(overview) + "\n", encoding="utf-8")
