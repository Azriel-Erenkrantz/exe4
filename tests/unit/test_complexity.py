"""Tests for cyclomatic complexity and LOC measurement."""

import ast

from graphrl.graphify.complexity import cyclomatic_complexity, lines_of_code


def test_cyclomatic_counts_decision_points():
    src = (
        "def f(x):\n    if x:\n        return 1\n"
        "    for i in range(x):\n        pass\n    return x and 2\n"
    )
    fn = ast.parse(src).body[0]
    # base 1 + if 1 + for 1 + boolop(2 values -> +1) = 4
    assert cyclomatic_complexity(fn) == 4


def test_cyclomatic_trivial_is_one():
    fn = ast.parse("def f():\n    return 1\n").body[0]
    assert cyclomatic_complexity(fn) == 1


def test_lines_of_code_excludes_blanks():
    src = "def f():\n\n    return 1\n"
    fn = ast.parse(src).body[0]
    assert lines_of_code(fn, src.splitlines()) == 2


def test_lines_of_code_missing_lineno_defaults_one():
    assert lines_of_code(ast.Load(), []) == 1
