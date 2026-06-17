"""Generate every report figure from in-memory pipeline results.

Thin glue over :mod:`graphrl.viz`: it owns *which* figures the report needs and
*where* they are written, while the actual drawing lives in the viz layer. The
before/after network renders share one spring layout so the remodularization is
visually attributable to colour (module) changes alone.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from graphrl.metrics.partition import MemberGraph
from graphrl.viz.curves import plot_metric_comparison, plot_metric_trajectory, plot_training_curves
from graphrl.viz.network import compute_layout, draw_member_graph


def generate_figures(
    member_graph: MemberGraph,
    before: np.ndarray,
    after: np.ndarray,
    history: dict[str, list[float]],
    metric_rows: dict[str, dict[str, float]],
    trajectory: list[dict],
    best_step: int,
    fig_dir: str | Path,
) -> dict[str, str]:
    """Write all figures; return ``{logical_name: file_path}``."""
    out = Path(fig_dir)
    out.mkdir(parents=True, exist_ok=True)
    layout = compute_layout(member_graph)
    paths: dict[str, str] = {}

    draw_member_graph(member_graph, before, out / "graph_before.png",
                      "BEFORE — file-based modules", pos=layout)
    paths["graph_before"] = str(out / "graph_before.png")
    draw_member_graph(member_graph, after, out / "graph_after.png",
                      "AFTER — RL-optimized modules", pos=layout)
    paths["graph_after"] = str(out / "graph_after.png")

    plot_training_curves(history, out / "training_curves.png")
    paths["training_curves"] = str(out / "training_curves.png")
    plot_metric_comparison(metric_rows, out / "metric_comparison.png")
    paths["metric_comparison"] = str(out / "metric_comparison.png")
    plot_metric_trajectory(trajectory, out / "eval_trajectory.png", best_step)
    paths["eval_trajectory"] = str(out / "eval_trajectory.png")
    return paths
