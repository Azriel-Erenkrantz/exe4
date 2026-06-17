"""Cyclomatic complexity and lines-of-code measurement.

These two cheap, language-agnostic metrics become per-node features in the MDP
state (``X``). McCabe complexity counts independent paths through a function;
we approximate it by counting decision points + 1, the standard formulation.
"""

from __future__ import annotations

import ast

# AST node types that each introduce one extra independent path.
_DECISION_NODES: tuple[type[ast.AST], ...] = (
    ast.If,
    ast.For,
    ast.AsyncFor,
    ast.While,
    ast.ExceptHandler,
    ast.With,
    ast.AsyncWith,
    ast.IfExp,
    ast.comprehension,
    ast.Assert,
    ast.Match,
)


def cyclomatic_complexity(node: ast.AST) -> int:
    """Return McCabe complexity for a function/class/module subtree.

    Decision points contribute 1 each; boolean operators contribute one per
    extra operand (``a and b and c`` → +2). Base complexity is 1.
    """
    complexity = 1
    for child in ast.walk(node):
        if isinstance(child, _DECISION_NODES):
            complexity += 1
        elif isinstance(child, ast.BoolOp):
            # `a and b and c` has 3 values → 2 extra branches.
            complexity += max(0, len(child.values) - 1)
        elif isinstance(child, ast.match_case):
            complexity += 1
    return complexity


def lines_of_code(node: ast.AST, source_lines: list[str]) -> int:
    """Count non-blank source lines spanned by ``node``.

    Uses ``lineno``/``end_lineno`` (Python ≥3.8). Blank lines inside the span
    are excluded so LOC reflects real code volume, matching how the report's
    token estimate is reasoned about.
    """
    start = getattr(node, "lineno", None)
    end = getattr(node, "end_lineno", None)
    if start is None or end is None:
        return 1
    span = source_lines[start - 1 : end]
    return sum(1 for line in span if line.strip()) or 1
