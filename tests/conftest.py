"""Shared pytest fixtures: a tiny synthetic package and graphs.

Building graphs from a *real* (tiny) package exercises GRAPHIFY end-to-end while
keeping tests fast and deterministic; a hand-built member graph gives metric
tests known, hand-checkable adjacency values.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from graphrl.graphify.analyzer import GraphifyAnalyzer
from graphrl.graphify.models import CodeGraph
from graphrl.metrics.partition import MemberGraph

_ALPHA = '''\
"""alpha module."""


def helper(x):
    """A helper."""
    return x + 1


class Engine:
    """An engine."""

    def run(self, n):
        """Run using helper."""
        total = 0
        for _ in range(n):
            total = helper(total)
        return total
'''

_BETA = '''\
"""beta module."""

from .alpha import Engine, helper


def use_engine(n):
    """Use the Engine and helper from alpha."""
    engine = Engine()
    return engine.run(n) + helper(n)
'''

_GRAPHIFY_CFG = {
    "include_globs": ["*.py"],
    "exclude_dir_names": ["__pycache__"],
    "edge_weights": {"import": 1.0, "call": 2.0, "contains": 0.5, "reference": 1.0},
    "self_loops": False,
}


@pytest.fixture
def tiny_repo(tmp_path: Path) -> Path:
    """Create a minimal two-module package and return its package root."""
    pkg = tmp_path / "pkg"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "alpha.py").write_text(_ALPHA, encoding="utf-8")
    (pkg / "beta.py").write_text(_BETA, encoding="utf-8")
    return tmp_path


@pytest.fixture
def graphify_config() -> dict:
    """Return the GRAPHIFY config used by tests."""
    return dict(_GRAPHIFY_CFG)


@pytest.fixture
def tiny_graph(tiny_repo: Path, graphify_config: dict) -> CodeGraph:
    """Run GRAPHIFY on the tiny package and return the CodeGraph."""
    analyzer = GraphifyAnalyzer(tiny_repo, graphify_config)
    return analyzer.analyze([tiny_repo / "pkg"])


@pytest.fixture
def tiny_member_graph(tiny_graph: CodeGraph) -> MemberGraph:
    """MemberGraph projection of the tiny package."""
    return MemberGraph.from_code_graph(tiny_graph)


@pytest.fixture
def synthetic_member_graph() -> MemberGraph:
    """A 4-node, two-cluster member graph with known adjacency for metric tests."""
    adjacency = np.array(
        [[0, 3, 0, 0], [3, 0, 1, 0], [0, 1, 0, 4], [0, 0, 4, 0]], dtype=np.float64
    )
    return MemberGraph(
        ids=["fn:a", "fn:b", "cls:C", "fn:d"],
        index={"fn:a": 0, "fn:b": 1, "cls:C": 2, "fn:d": 3},
        adjacency=adjacency,
        home=np.array([0, 0, 1, 1], dtype=np.int64),
        home_names=["m0", "m1"],
        loc=np.array([5, 10, 20, 8], dtype=np.float64),
        cyclomatic=np.array([1, 3, 2, 4], dtype=np.float64),
        kinds=["function", "function", "class", "function"],
    )
