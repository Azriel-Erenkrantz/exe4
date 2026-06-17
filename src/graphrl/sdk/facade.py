"""GraphRLSDK — the single entry point to all business logic.

Per the course architecture, every capability (GRAPHIFY, vault export, env
construction, PPO training, evaluation, oracle baselines, token accounting) is
reachable here; the CLI and report writer contain *no* logic of their own and
only call these methods.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from graphrl.env.remodularize_env import RemodularizeEnv
from graphrl.graphify.analyzer import GraphifyAnalyzer, discover_files
from graphrl.graphify.models import CodeGraph
from graphrl.metrics.partition import DEPENDENCY_KINDS, MOVABLE_KINDS, MemberGraph
from graphrl.obsidian.vault import VaultExporter
from graphrl.rl.evaluate import search_best_partition
from graphrl.rl.ppo import PPOTrainer
from graphrl.sdk import oracle, partitions, tokens
from graphrl.shared.config import load_config, resolve_path


class GraphRLSDK:
    """Facade over the full reverse-engineering + remodularization pipeline."""

    def __init__(self) -> None:
        """Load the four JSON config bundles the pipeline stages depend on."""
        self.paths = load_config("paths")
        self.graphify_cfg = load_config("graphify")
        self.env_cfg = load_config("env")
        self.ppo_cfg = load_config("ppo")

    # ── Stage 1: GRAPHIFY ────────────────────────────────────────────────
    def roots(self) -> list[Path]:
        """Resolve the configured Skills-module roots to absolute paths."""
        return [resolve_path(r) for r in self.paths["skills_module_roots"]]

    def analyzed_files(self) -> list[Path]:
        """The concrete .py files GRAPHIFY ingests (for token accounting)."""
        return discover_files(
            self.roots(), self.graphify_cfg.get("include_globs", ["*.py"]),
            set(self.graphify_cfg.get("exclude_dir_names", [])),
        )

    def build_graph(self) -> CodeGraph:
        """Run GRAPHIFY over the Skills module and persist ``graph.json``."""
        analyzer = GraphifyAnalyzer(resolve_path(self.paths["subject_repo_dir"]), self.graphify_cfg)
        graph = analyzer.analyze(self.roots())
        graph.save(resolve_path(self.paths["graph_json"]))
        return graph

    def load_graph(self) -> CodeGraph:
        """Load a previously saved graph."""
        return CodeGraph.load(resolve_path(self.paths["graph_json"]))

    def member_graph(self, graph: CodeGraph) -> MemberGraph:
        """Project the code graph onto its movable-member substrate."""
        return MemberGraph.from_code_graph(graph)

    # ── Stage 2/3: environment + RL ──────────────────────────────────────
    def make_env(self, member_graph: MemberGraph, seed: int = 0) -> RemodularizeEnv:
        """Construct the custom MDP environment over the member graph."""
        return RemodularizeEnv(member_graph, self.env_cfg, np.random.default_rng(seed))

    def train(
        self, env: RemodularizeEnv, iterations: int | None = None, perturb: float = 0.15
    ) -> PPOTrainer:
        """Train a PPO+GAE agent; returns the fitted trainer (history inside)."""
        cfg = dict(self.ppo_cfg)
        if iterations is not None:
            cfg["total_iterations"] = iterations
        trainer = PPOTrainer(env, config=cfg)
        trainer.train(perturb=perturb)
        return trainer

    def evaluate(
        self, env: RemodularizeEnv, trainer: PPOTrainer, steps: int = 400, restarts: int = 6
    ) -> tuple[np.ndarray, list[dict], int]:
        """Deploy the policy as a search operator; return best partition + trace."""
        return search_best_partition(env, trainer.net, steps, trainer.device, restarts=restarts)

    def oracle(self, member_graph: MemberGraph) -> dict[str, np.ndarray]:
        """Classical baselines (modularity ceiling) for comparison."""
        seed = int(self.ppo_cfg.get("seed", 0))
        return {
            "louvain": oracle.louvain_partition(member_graph, seed),
            "greedy": oracle.greedy_partition(member_graph),
        }

    # ── Stage 1 deliverable + Stage 4 accounting ─────────────────────────
    def export_full_vault(self, graph: CodeGraph) -> dict[str, int]:
        """Render the complete GRAPHIFY graph as an Obsidian vault."""
        target = resolve_path(self.paths["vault_dir"]) / "full"
        return VaultExporter(graph).export(
            partitions.home_partition_names(graph), target,
            overview_title="PythonClaw Skills — Full Graph",
        )

    def export_member_vaults(
        self, graph: CodeGraph, member_graph: MemberGraph, after: np.ndarray
    ) -> dict[str, dict[str, int]]:
        """Render the before (file) and after (agent) member-graph vaults."""
        exporter = VaultExporter(graph)
        base = resolve_path(self.paths["vault_dir"])
        before = exporter.export(
            partitions.member_home_names(member_graph), base / "before",
            include_kinds=MOVABLE_KINDS, include_edge_kinds=DEPENDENCY_KINDS,
            overview_title="Before — file-based modules",
        )
        after_stats = exporter.export(
            partitions.member_partition_names(member_graph, after), base / "after",
            include_kinds=MOVABLE_KINDS, include_edge_kinds=DEPENDENCY_KINDS,
            overview_title="After — RL-optimized modules",
        )
        return {"before": before, "after": after_stats}

    def token_report(self) -> dict:
        """Stage-4 token & resource analysis bundle."""
        repo = resolve_path(self.paths["subject_repo_dir"])
        skills_dir = repo / "pythonclaw" / "templates" / "skills"
        return {
            "source": tokens.source_tokens(self.analyzed_files()),
            "tiers": tokens.skill_tier_tokens(skills_dir),
        }
