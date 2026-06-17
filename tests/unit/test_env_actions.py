"""Tests for the discrete architectural actions."""

import numpy as np

from graphrl.env import actions


def _part():
    return np.array([0, 0, 1, 1], dtype=np.int64)


def test_stay_is_noop():
    new, k, valid = actions.apply_action(_part(), 2, 0, actions.STAY, [(1, 5.0)], 10)
    assert valid and k == 2
    assert np.array_equal(new, _part())


def test_join_moves_focal():
    new, k, valid = actions.apply_action(_part(), 2, 0, actions.JOIN_1, [(1, 5.0)], 10)
    assert valid
    assert new[0] == new[2]  # focal joined community of node 2 (label 1)


def test_join_invalid_when_no_neighbor():
    new, k, valid = actions.apply_action(_part(), 2, 0, actions.JOIN_2, [(1, 5.0)], 10)
    assert not valid
    assert np.array_equal(new, _part())


def test_isolate_creates_new_module():
    new, k, valid = actions.apply_action(_part(), 2, 1, actions.ISOLATE, [(1, 5.0)], 10)
    assert valid and k == 3
    assert new[1] not in (new[0], new[2])


def test_isolate_blocked_by_cap():
    new, k, valid = actions.apply_action(_part(), 2, 0, actions.ISOLATE, [(1, 5.0)], 2)
    assert not valid and k == 2


def test_merge_folds_community():
    new, k, valid = actions.apply_action(_part(), 2, 0, actions.MERGE, [(1, 5.0)], 10)
    assert valid and k == 1
    assert len(np.unique(new)) == 1


def test_merge_invalid_without_neighbor():
    new, k, valid = actions.apply_action(_part(), 2, 0, actions.MERGE, [], 10)
    assert not valid


def test_action_names_cover_all():
    assert len(actions.ACTION_NAMES) == actions.NUM_ACTIONS
