"""Tests for oracle baselines and partition-name mappings."""

import numpy as np

from graphrl.sdk import partitions
from graphrl.sdk.oracle import greedy_partition, louvain_partition, member_to_nx


def test_member_to_nx_edges(synthetic_member_graph):
    graph = member_to_nx(synthetic_member_graph)
    assert graph.number_of_nodes() == 4
    assert graph.number_of_edges() == 3


def test_louvain_partition_shape(synthetic_member_graph):
    part = louvain_partition(synthetic_member_graph, seed=0)
    assert part.shape == (synthetic_member_graph.n,)
    assert part.dtype == np.int64


def test_greedy_partition_shape(synthetic_member_graph):
    part = greedy_partition(synthetic_member_graph)
    assert part.shape == (synthetic_member_graph.n,)


def test_member_partition_names(synthetic_member_graph):
    names = partitions.member_partition_names(synthetic_member_graph, synthetic_member_graph.home)
    assert names["fn:a"] == "module_00"
    assert names["cls:C"] == "module_01"


def test_member_home_names(synthetic_member_graph):
    names = partitions.member_home_names(synthetic_member_graph)
    assert names["fn:a"] == "m0"
    assert names["fn:d"] == "m1"


def test_home_partition_names(tiny_graph):
    names = partitions.home_partition_names(tiny_graph)
    assert names["fn:pkg.alpha.helper"] == "pkg.alpha"
