"""GRAPHIFY orchestrator: source tree → :class:`CodeGraph`.

Walks the configured *Skills*-module roots, runs the collector then resolver,
and assembles a single directed weighted graph. Files that fail to parse are
skipped with a warning rather than aborting the whole analysis.
"""

from __future__ import annotations

import ast
from datetime import datetime, timezone
from pathlib import Path

from graphrl.graphify.collector import collect_module
from graphrl.graphify.models import CodeGraph
from graphrl.graphify.resolver import resolve_edges
from graphrl.graphify.symbols import SymbolIndex
from graphrl.shared.logging_setup import get_logger
from graphrl.shared.version import __version__

logger = get_logger(__name__)


def path_to_module(file: Path, package_root: Path) -> str:
    """Map a ``.py`` path to a dotted module name relative to the package root."""
    rel = file.resolve().relative_to(package_root.resolve()).with_suffix("")
    parts = [p for p in rel.parts if p != "__init__"]
    return ".".join(parts)


def discover_files(
    roots: list[Path], include_globs: list[str], exclude_dirs: set[str]
) -> list[Path]:
    """Expand file/dir roots into a sorted, de-duplicated list of source files."""
    found: set[Path] = set()
    for root in roots:
        if root.is_file():
            found.add(root.resolve())
        elif root.is_dir():
            for pattern in include_globs:
                for path in root.rglob(pattern):
                    if exclude_dirs.isdisjoint(set(path.parts)):
                        found.add(path.resolve())
    return sorted(found)


class GraphifyAnalyzer:
    """Build a :class:`CodeGraph` from a set of source roots."""

    def __init__(self, package_root: Path, config: dict) -> None:
        """Store the package root and GRAPHIFY config (edge weights, filters)."""
        self.package_root = package_root
        self.config = config
        self.weights: dict[str, float] = config["edge_weights"]

    def analyze(self, roots: list[Path]) -> CodeGraph:
        """Run both passes and return the assembled graph."""
        files = discover_files(
            roots,
            self.config.get("include_globs", ["*.py"]),
            set(self.config.get("exclude_dir_names", [])),
        )
        collected = [m for m in (self._collect(f) for f in files) if m is not None]
        index = SymbolIndex.build(collected)
        graph = CodeGraph(meta=self._meta(files, collected))
        for module in collected:
            for node in module.nodes:
                graph.add_node(node)
            for edge in module.contains:
                graph.add_edge(edge)
        for edge in resolve_edges(
            collected, index, self.weights,
            allow_self_loops=self.config.get("self_loops", False),
        ):
            graph.add_edge(edge)
        logger.info("GRAPHIFY: %d nodes, %d edges from %d files",
                    len(graph.nodes), len(graph.edges), len(files))
        return graph

    def _collect(self, file: Path):  # noqa: ANN202 — returns CollectedModule | None
        """Parse one file, returning its CollectedModule (or None on error)."""
        module_name = path_to_module(file, self.package_root)
        try:
            source = file.read_text(encoding="utf-8")
            ast.parse(source)  # fail fast for syntax errors before full collect
        except (OSError, SyntaxError) as exc:
            logger.warning("Skipping %s: %s", file, exc)
            return None
        rel_file = str(file.resolve().relative_to(self.package_root.resolve()))
        return collect_module(module_name, rel_file, source)

    def _meta(self, files: list[Path], collected: list) -> dict:
        """Provenance metadata embedded in the graph JSON."""
        return {
            "generator": f"GRAPHIFY/graphrl {__version__}",
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "package_root": str(self.package_root),
            "file_count": len(files),
            "module_count": len(collected),
            "granularity": self.config.get("granularity", "function"),
        }
