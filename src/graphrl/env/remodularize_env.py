"""The custom MDP environment — no Gymnasium, by design.

Module count changes every step (split/merge), so a fixed Gym ``observation_space``
would be a straitjacket. This hand-rolled env exposes a tiny ``reset``/``step``
contract over an *egocentric* focal-node view, manages the mutable partition,
and emits the shaped reward. The environment — not the agent — picks each focal
node, biased toward mis-placed members (a built-in curriculum).
"""

from __future__ import annotations

import numpy as np

from graphrl.env.actions import NUM_ACTIONS, apply_action
from graphrl.env.features import StaticFeatures, feature_matrix
from graphrl.env.neighborhood import intra_fraction, rank_neighbor_communities
from graphrl.env.observation import OBS_DIM, build_observation
from graphrl.env.reward import RewardWeights, step_reward
from graphrl.env.skill_groups import skill_group_ids
from graphrl.metrics.architecture import summarize
from graphrl.metrics.partition import MemberGraph
from graphrl.shared.config import load_config


class RemodularizeEnv:
    """Variable-module-count remodularization MDP over a fixed member graph."""

    def __init__(
        self, member_graph: MemberGraph, config: dict | None = None,
        rng: np.random.Generator | None = None,
    ) -> None:
        """Precompute static features, skill groups and reward weights."""
        cfg = config or load_config("env")
        self.mg = member_graph
        self.adjacency = member_graph.adjacency
        self.n = member_graph.n
        self.static = StaticFeatures.build(member_graph)
        self.groups = skill_group_ids(member_graph)
        self.weights = RewardWeights.from_config(cfg)
        self.max_steps = int(cfg["max_steps"])
        self.max_modules = int(cfg["max_modules"])
        self.rng = rng or np.random.default_rng(int(cfg.get("seed", 0)))
        self.obs_dim = OBS_DIM
        self.action_dim = NUM_ACTIONS
        self.partition = member_graph.home.copy()
        self.num_comms = int(np.unique(self.partition).size)
        self.steps = 0
        self._metrics = summarize(self.adjacency, self.partition)
        self._focal = 0

    def reset(self, perturb: float = 0.0) -> np.ndarray:
        """Start a new episode from the home partition, optionally perturbed."""
        _, inverse = np.unique(self.mg.home, return_inverse=True)
        self.partition = inverse.astype(np.int64)
        self.num_comms = int(self.partition.max()) + 1
        if perturb > 0.0:
            self._perturb(perturb)
        self.steps = 0
        self._metrics = summarize(self.adjacency, self.partition)
        self._focal = self._select_focal()
        return self._observe()

    def _perturb(self, fraction: float) -> None:
        """Randomly reassign a fraction of members to create training headroom."""
        count = int(fraction * self.n)
        victims = self.rng.choice(self.n, size=count, replace=False)
        self.partition[victims] = self.rng.integers(0, self.num_comms, size=count)
        _, inverse = np.unique(self.partition, return_inverse=True)
        self.partition = inverse.astype(np.int64)
        self.num_comms = int(self.partition.max()) + 1

    def _select_focal(self) -> int:
        """Sample a focal member, biased toward mis-placed (low-intra) nodes."""
        misfit = np.array(
            [1.0 - intra_fraction(self.adjacency, self.partition, i) for i in range(self.n)]
        )
        weights = misfit + 0.05  # epsilon keeps every node reachable
        return int(self.rng.choice(self.n, p=weights / weights.sum()))

    def _ranked(self) -> list[tuple[int, float]]:
        """Ranked candidate destination modules for the current focal node."""
        return rank_neighbor_communities(
            self.adjacency, self.partition, self._focal, self.num_comms
        )

    def _observe(self) -> np.ndarray:
        """Build the observation for the current focal node."""
        return build_observation(
            self.static, self.adjacency, self.partition, self.num_comms,
            self._focal, self._metrics, self._ranked(),
        )

    def _violations(self, partition: np.ndarray, focal: int) -> int:
        """Count same-skill mates separated from ``focal`` (loading invariant)."""
        group = self.groups[focal]
        if group < 0:
            return 0
        mates = (self.groups == group) & (np.arange(self.n) != focal)
        return int(np.count_nonzero(partition[mates] != partition[focal]))

    def step(self, action: int) -> tuple[np.ndarray, float, bool, dict]:
        """Apply ``action`` to the focal node and advance the MDP one step."""
        ranked = self._ranked()
        before = self._metrics
        new_p, new_k, valid = apply_action(
            self.partition, self.num_comms, self._focal, action, ranked, self.max_modules
        )
        after = summarize(self.adjacency, new_p)
        violations = self._violations(new_p, self._focal)
        reward = step_reward(before, after, violations, not valid, self.weights)
        self.partition, self.num_comms, self._metrics = new_p, new_k, after
        self.steps += 1
        done = self.steps >= self.max_steps
        self._focal = self._select_focal()
        info = {"valid": valid, "metrics": after, "violations": violations}
        return self._observe(), reward, done, info

    def feature_matrix(self) -> np.ndarray:
        """Current full X ∈ R^{|V|×D} (for reporting/inspection)."""
        return feature_matrix(self.static, self.adjacency, self.partition, self.num_comms)
