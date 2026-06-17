"""Tests for the feature matrix X and observation builder."""

import numpy as np

from graphrl.constants import FEATURE_DIM
from graphrl.env.features import StaticFeatures, feature_matrix, focal_dynamic, focal_feature_row
from graphrl.env.observation import OBS_DIM, build_observation
from graphrl.metrics.architecture import summarize


def test_static_features_shapes(synthetic_member_graph):
    mg = synthetic_member_graph
    static = StaticFeatures.build(mg)
    assert static.loc_norm.shape == (mg.n,)
    assert static.is_class[2] == 1.0  # node index 2 is the class


def test_focal_feature_row_length(synthetic_member_graph):
    mg = synthetic_member_graph
    static = StaticFeatures.build(mg)
    dyn = focal_dynamic(mg.adjacency, mg.home, 2, 1, mg.n)
    row = focal_feature_row(static, dyn, 1)
    assert row.shape == (FEATURE_DIM,)


def test_feature_matrix_shape(synthetic_member_graph):
    mg = synthetic_member_graph
    static = StaticFeatures.build(mg)
    matrix = feature_matrix(static, mg.adjacency, mg.home, 2)
    assert matrix.shape == (mg.n, FEATURE_DIM)


def test_observation_dimension(synthetic_member_graph):
    mg = synthetic_member_graph
    static = StaticFeatures.build(mg)
    metrics = summarize(mg.adjacency, mg.home)
    obs = build_observation(static, mg.adjacency, mg.home, 2, 1, metrics, [(1, 1.0)])
    assert obs.shape == (OBS_DIM,)
    assert obs.dtype == np.float32
