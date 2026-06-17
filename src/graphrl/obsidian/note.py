"""Render one CodeGraph node as an Obsidian Markdown note.

Each note follows the brief's "Anatomy of a Note": a YAML frontmatter block
(type/module/community/metrics) plus a body whose ``[[wikilinks]]`` are exactly
the node's outgoing dependency edges. Those wikilinks are what turn a folder of
static text into the live graph Obsidian's Graph View renders.
"""

from __future__ import annotations

from graphrl.constants import EDGE_CALL, EDGE_CONTAINS, EDGE_IMPORT, EDGE_REFERENCE
from graphrl.graphify.models import Node

_SECTION_TITLES = {
    EDGE_CALL: "Calls",
    EDGE_IMPORT: "Imports",
    EDGE_CONTAINS: "Contains",
    EDGE_REFERENCE: "References",
}
_KIND_BLURB = {
    "module": "Python module — a file-level container of classes and functions.",
    "class": "Class definition; groups related methods and state.",
    "function": "Function or method — the finest movable unit in remodularization.",
}


def _frontmatter(node: Node, community: str) -> str:
    """Build the YAML frontmatter block for a node."""
    lines = [
        "---",
        f'type: "{node.kind}"',
        f'name: "{node.name}"',
        f'module: "{node.module}"',
        f'community: "{community}"',
        f'file: "{node.file}"',
        f"loc: {node.loc}",
        f"cyclomatic: {node.cyclomatic}",
        f"lineno: {node.lineno}",
        "---",
    ]
    return "\n".join(lines)


def render_note(
    node: Node,
    community: str,
    out_edges: list[tuple[str, str, float]],
    title_of: dict[str, str],
) -> str:
    """Return the full Markdown text for ``node`` including dependency wikilinks."""
    parts = [_frontmatter(node, community), "", f"# {node.name}", ""]
    parts.append(f"`{node.qualname}`")
    parts.append("")
    parts.append(_KIND_BLURB.get(node.kind, ""))
    parts.append("")

    grouped: dict[str, list[str]] = {}
    for target, kind, weight in out_edges:
        title = title_of.get(target)
        if title is None:
            continue
        grouped.setdefault(kind, []).append(f"- [[{title}]] (w={weight:g})")

    for kind, title in _SECTION_TITLES.items():
        if kind in grouped:
            parts.append(f"## {title}")
            parts.extend(sorted(grouped[kind]))
            parts.append("")

    if not grouped:
        parts.append("> Leaf node — no outgoing dependencies.")
        parts.append("")
    return "\n".join(parts)
