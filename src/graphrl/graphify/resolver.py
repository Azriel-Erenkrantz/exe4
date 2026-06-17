"""Second GRAPHIFY pass: turn scopes + imports into dependency edges.

Edges are aggregated by ``(source, target, kind)`` so repeated calls add weight
rather than spawning parallel edges. Import targets are resolved through
relative-import arithmetic so ``from ..config import X`` links to the right
module node.
"""

from __future__ import annotations

import ast

from graphrl.constants import EDGE_CALL, EDGE_IMPORT, EDGE_REFERENCE
from graphrl.graphify.collector import CollectedModule
from graphrl.graphify.models import Edge
from graphrl.graphify.symbols import SymbolIndex


def _resolve_relative(importer: str, raw: str) -> str:
    """Resolve a (possibly relative) import string to an absolute module name."""
    if not raw.startswith("."):
        return raw
    level = len(raw) - len(raw.lstrip("."))
    name = raw.lstrip(".")
    parts = importer.split(".")
    base = parts[:-level] if level <= len(parts) else []
    if name:
        base = base + name.split(".")
    return ".".join(base)


def _callee(call: ast.Call) -> tuple[str | None, bool]:
    """Extract (callee simple-name, is_self_method) from a Call node."""
    func = call.func
    if isinstance(func, ast.Name):
        return func.id, False
    if isinstance(func, ast.Attribute):
        is_self = isinstance(func.value, ast.Name) and func.value.id == "self"
        return func.attr, is_self
    return None, False


def resolve_edges(
    collected: list[CollectedModule],
    index: SymbolIndex,
    weights: dict[str, float],
    *,
    allow_self_loops: bool = False,
) -> list[Edge]:
    """Resolve all import, call and reference edges across the codebase."""
    agg: dict[tuple[str, str, str], float] = {}

    def add(src: str, tgt: str, kind: str, weight: float) -> None:
        if src == tgt and not allow_self_loops:
            return
        agg[(src, tgt, kind)] = agg.get((src, tgt, kind), 0.0) + weight

    for module in collected:
        for raw in module.imports:
            target_mod = _resolve_relative(module.module_name, raw)
            if target_mod in index.modules:
                add(module.module_id, f"mod:{target_mod}", EDGE_IMPORT, weights["import"])

    for module in collected:
        for scope in module.scopes:
            _scope_edges(scope, index, weights, add)

    return [Edge(s, t, k, round(w, 4)) for (s, t, k), w in sorted(agg.items())]


def _scope_edges(scope, index: SymbolIndex, weights: dict[str, float], add) -> None:  # noqa: ANN001
    """Emit call + reference edges for one function/method scope."""
    call_func_names: set[int] = set()
    for node in ast.walk(scope.ast_node):
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name):
                call_func_names.add(id(node.func))
            name, is_self = _callee(node)
            if name:
                tgt = index.resolve(name, scope.module_name, scope.class_name, is_self)
                if tgt:
                    add(scope.node_id, tgt, EDGE_CALL, weights["call"])
    for node in ast.walk(scope.ast_node):
        if (
            isinstance(node, ast.Name)
            and isinstance(node.ctx, ast.Load)
            and id(node) not in call_func_names
        ):
            tgt = index.resolve(node.id, scope.module_name, scope.class_name, False)
            if tgt and tgt != scope.node_id:
                add(scope.node_id, tgt, EDGE_REFERENCE, weights["reference"])
