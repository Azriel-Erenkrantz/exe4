"""Skill-cohesion invariant for the reward's structural penalty.

A deployable catalog skill (``templates/skills/<category>/<skill>/``) is a
*progressive-disclosure unit*: its ``SKILL.md`` (L1/L2) references its bundled
scripts (L3). Scattering those functions across modules would break the loading
logic, so the env penalises separating same-skill members. Core-engine modules
(``skill_loader``, ``skillhub``, ``tools``) carry no such constraint — they are
exactly what we *want* the agent free to refactor.
"""

from __future__ import annotations

import numpy as np

from graphrl.metrics.partition import MemberGraph

_SKILL_MARKER = "templates.skills."


def _group_label(module: str) -> str | None:
    """Return ``'<category>.<skill>'`` for catalog skills, else ``None``."""
    if _SKILL_MARKER not in module:
        return None
    tail = module.split(_SKILL_MARKER, 1)[1].split(".")
    if len(tail) >= 2:
        return f"{tail[0]}.{tail[1]}"
    return None


def skill_group_ids(member_graph: MemberGraph) -> np.ndarray:
    """Map each member to an integer skill-group id (-1 = unconstrained core).

    Members sharing a group id (>=0) should remain co-located; the env counts
    how many are split apart and charges ``skill_loading_penalty`` per offence.
    """
    labels: list[int] = []
    seen: dict[str, int] = {}
    home_module = {
        mid: member_graph.home_names[int(member_graph.home[i])]
        for i, mid in enumerate(member_graph.ids)
    }
    for mid in member_graph.ids:
        group = _group_label(home_module[mid])
        if group is None:
            labels.append(-1)
        else:
            labels.append(seen.setdefault(group, len(seen)))
    return np.array(labels, dtype=np.int64)
