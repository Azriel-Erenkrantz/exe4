"""End-to-end pipeline: GRAPHIFY → vault → train → evaluate → figures → report.

This is the orchestration the ``graphrl all`` command runs. It wires the SDK
stage methods together, computes the start/end heavy metrics (betweenness once —
edges are partition-invariant), and hands a fully-populated results dict to the
report writer.
"""

from __future__ import annotations

from collections import Counter

from graphrl.metrics.architecture import summarize
from graphrl.metrics.centrality import betweenness_centrality
from graphrl.sdk.bugs import detect_bottlenecks, detect_bugs
from graphrl.sdk.facade import GraphRLSDK
from graphrl.sdk.figures import generate_figures
from graphrl.sdk.results import assemble_results, save_results
from graphrl.shared.config import resolve_path
from graphrl.shared.logging_setup import get_logger

logger = get_logger(__name__)


def run_full_pipeline(
    *, train_iters: int | None = None, eval_steps: int = 400,
    restarts: int = 6, seed: int = 0, perturb: float = 0.15,
) -> dict:
    """Execute the whole assignment pipeline and return the results dict."""
    sdk = GraphRLSDK()
    logger.info("Stage 1: GRAPHIFY static analysis")
    graph = sdk.build_graph()
    member_graph = sdk.member_graph(graph)
    home = member_graph.home

    before = summarize(member_graph.adjacency, home)
    betweenness = betweenness_centrality(member_graph.adjacency)
    logger.info("Before: %s", {k: round(v, 4) for k, v in before.items()})

    logger.info("Stage 2/3: PPO+GAE remodularization")
    env = sdk.make_env(member_graph, seed)
    trainer = sdk.train(env, train_iters, perturb)
    after_part, trajectory, best_step = sdk.evaluate(env, trainer, eval_steps, restarts)
    after = summarize(member_graph.adjacency, after_part)
    logger.info("After:  %s", {k: round(v, 4) for k, v in after.items()})

    oracle_parts = sdk.oracle(member_graph)
    metric_rows = {"before": before, "after": after}
    metric_rows.update({k: summarize(member_graph.adjacency, v) for k, v in oracle_parts.items()})

    logger.info("Stage 4: figures, vaults, accounting, report")
    figures = generate_figures(
        member_graph, home, after_part, trainer.history, metric_rows,
        trajectory, best_step, resolve_path(sdk.paths["figures_dir"]),
    )
    vaults = {
        "full": sdk.export_full_vault(graph),
        **sdk.export_member_vaults(graph, member_graph, after_part),
    }
    bugs = detect_bugs(graph, member_graph, betweenness)
    bottlenecks = detect_bottlenecks(member_graph, betweenness)

    ckpt_dir = resolve_path(sdk.paths["checkpoints_dir"])
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    trainer.save(str(ckpt_dir / "policy.pt"))

    results = assemble_results(
        graph.meta,
        {
            "node_kinds": dict(Counter(n.kind for n in graph.nodes.values())),
            "edge_count": len(graph.edges), "members": member_graph.n,
        },
        metric_rows, trainer.history,
        {"best_step": best_step, "eval_steps": eval_steps, "restarts": restarts,
         "modules_before": int(before["num_modules"]), "modules_after": int(after["num_modules"])},
        bugs, sdk.token_report(), vaults, figures, bottlenecks,
    )
    save_results(results, resolve_path(sdk.paths["results_dir"]) / "results.json")
    return results
