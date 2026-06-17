"""First GRAPHIFY pass: collect definitions from one module's AST.

Produces the *vertices* (module, class, function/method nodes), the structural
``contains`` edges, the list of imported module names, and the function/method
"scopes" whose bodies the resolver will later scan for call edges. Splitting
collection (this file) from resolution (``resolver.py``) keeps each pass small
and independently testable.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass, field

from graphrl.constants import EDGE_CONTAINS, NODE_CLASS, NODE_FUNCTION, NODE_MODULE
from graphrl.graphify.complexity import cyclomatic_complexity, lines_of_code
from graphrl.graphify.models import Edge, Node


@dataclass(slots=True)
class Scope:
    """A function/method body awaiting call resolution."""

    node_id: str
    ast_node: ast.AST
    class_name: str | None
    module_name: str


@dataclass(slots=True)
class CollectedModule:
    """Everything extracted from a single source file."""

    module_id: str
    module_name: str
    file: str
    nodes: list[Node] = field(default_factory=list)
    contains: list[Edge] = field(default_factory=list)
    imports: list[str] = field(default_factory=list)
    scopes: list[Scope] = field(default_factory=list)
    local_defs: dict[str, str] = field(default_factory=dict)


def collect_module(module_name: str, file: str, source: str) -> CollectedModule:
    """Parse ``source`` and return its :class:`CollectedModule`."""
    tree = ast.parse(source)
    lines = source.splitlines()
    module_id = f"mod:{module_name}"
    result = CollectedModule(module_id=module_id, module_name=module_name, file=file)
    result.nodes.append(
        Node(
            id=module_id, kind=NODE_MODULE, name=module_name.split(".")[-1],
            qualname=module_name, module=module_name, file=file, lineno=1,
            loc=sum(1 for ln in lines if ln.strip()) or 1,
            cyclomatic=cyclomatic_complexity(tree),
        )
    )
    _collect_imports(tree, result)
    for item in tree.body:
        if isinstance(item, ast.ClassDef):
            _collect_class(item, module_name, file, lines, result)
        elif isinstance(item, ast.FunctionDef | ast.AsyncFunctionDef):
            _collect_function(item, module_name, file, lines, result, class_name=None)
    return result


def _collect_imports(tree: ast.Module, result: CollectedModule) -> None:
    """Record imported module dotted-names (external/internal sorted later)."""
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            result.imports.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            prefix = "." * node.level
            result.imports.append(f"{prefix}{node.module}")


def _collect_class(
    item: ast.ClassDef, module: str, file: str, lines: list[str], result: CollectedModule
) -> None:
    """Add a class node, its contains edge, and recurse into its methods."""
    cls_id = f"cls:{module}.{item.name}"
    result.nodes.append(
        Node(
            id=cls_id, kind=NODE_CLASS, name=item.name, qualname=f"{module}.{item.name}",
            module=module, file=file, lineno=item.lineno,
            loc=lines_of_code(item, lines), cyclomatic=cyclomatic_complexity(item),
        )
    )
    result.local_defs[item.name] = cls_id
    result.contains.append(Edge(result.module_id, cls_id, EDGE_CONTAINS, 0.5))
    for sub in item.body:
        if isinstance(sub, ast.FunctionDef | ast.AsyncFunctionDef):
            _collect_function(sub, module, file, lines, result, class_name=item.name, parent=cls_id)


def _collect_function(
    item: ast.AST, module: str, file: str, lines: list[str],
    result: CollectedModule, class_name: str | None, parent: str | None = None,
) -> None:
    """Add a function/method node plus its contains edge and resolution scope."""
    name = item.name  # type: ignore[attr-defined]
    dotted = f"{class_name}.{name}" if class_name else name
    fn_id = f"fn:{module}.{dotted}"
    result.nodes.append(
        Node(
            id=fn_id, kind=NODE_FUNCTION, name=name, qualname=f"{module}.{dotted}",
            module=module, file=file, lineno=item.lineno,  # type: ignore[attr-defined]
            loc=lines_of_code(item, lines), cyclomatic=cyclomatic_complexity(item),
        )
    )
    result.local_defs.setdefault(name, fn_id)
    result.contains.append(Edge(parent or result.module_id, fn_id, EDGE_CONTAINS, 0.5))
    result.scopes.append(Scope(fn_id, item, class_name, module))
