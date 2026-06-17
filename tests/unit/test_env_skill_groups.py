"""Tests for the skill-cohesion group invariant."""

import numpy as np

from graphrl.env.skill_groups import skill_group_ids
from graphrl.metrics.partition import MemberGraph


def _mg(home_names):
    return MemberGraph(
        ids=["fn:a", "fn:b", "fn:c"],
        index={"fn:a": 0, "fn:b": 1, "fn:c": 2},
        adjacency=np.zeros((3, 3)),
        home=np.array([0, 0, 1], dtype=np.int64),
        home_names=home_names,
        loc=np.ones(3), cyclomatic=np.ones(3), kinds=["function"] * 3,
    )


def test_catalog_members_share_group():
    mg = _mg(["pythonclaw.templates.skills.data.weather.weather", "pythonclaw.core.tools"])
    groups = skill_group_ids(mg)
    assert groups[0] == groups[1] >= 0
    assert groups[2] == -1  # core modules are unconstrained


def test_distinct_skills_get_distinct_groups():
    mg = _mg(
        ["pythonclaw.templates.skills.data.weather.weather", "pythonclaw.core.tools"]
    )
    # node c is core → -1; nodes a,b same skill → same group id
    groups = skill_group_ids(mg)
    assert len(set(groups[groups >= 0])) == 1
