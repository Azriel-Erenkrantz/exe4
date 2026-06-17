"""Tests for visualisation + figure generation (assert files are written)."""

from pathlib import Path

from graphrl.metrics.architecture import summarize
from graphrl.sdk.figures import generate_figures
from graphrl.viz.curves import plot_metric_comparison, plot_metric_trajectory, plot_training_curves
from graphrl.viz.network import compute_layout, draw_member_graph

_HIST_KEYS = ("iteration", "mean_return", "mean_modularity", "mean_coupling",
              "policy_loss", "value_loss", "entropy", "approx_kl", "clip_fraction")


def _history():
    return {k: [1.0, 2.0, 3.0] for k in _HIST_KEYS}


def test_draw_member_graph(synthetic_member_graph, tmp_path):
    out = tmp_path / "g.png"
    pos = compute_layout(synthetic_member_graph)
    draw_member_graph(synthetic_member_graph, synthetic_member_graph.home, out, "t", pos)
    assert out.exists()


def test_training_curves(tmp_path):
    out = tmp_path / "c.png"
    plot_training_curves(_history(), out)
    assert out.exists()


def test_metric_comparison_and_trajectory(tmp_path):
    rows = {
        "before": {"modularity": 0.5, "cohesion": 0.8, "coupling_ratio": 0.2},
        "after": {"modularity": 0.6, "cohesion": 0.9, "coupling_ratio": 0.1},
    }
    plot_metric_comparison(rows, tmp_path / "m.png")
    traj = [{"modularity": 0.5, "cohesion": 0.8, "coupling_ratio": 0.2}] * 4
    plot_metric_trajectory(traj, tmp_path / "t.png", 2)
    assert (tmp_path / "m.png").exists() and (tmp_path / "t.png").exists()


def test_generate_figures(synthetic_member_graph, tmp_path):
    mg = synthetic_member_graph
    summary = summarize(mg.adjacency, mg.home)
    rows = {"before": summary, "after": summary, "louvain": summary, "greedy": summary}
    figures = generate_figures(mg, mg.home, mg.home, _history(), rows, [summary] * 3, 0, tmp_path)
    assert all(Path(p).exists() for p in figures.values())
    assert set(figures) == {"graph_before", "graph_after", "training_curves",
                            "metric_comparison", "eval_trajectory"}
