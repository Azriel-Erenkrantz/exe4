"""Training-history and metric-comparison plots for the report.

Covers the brief's "Metric & Ablation Analysis": reward across training, the
before/after/oracle bar comparison, and the per-step evaluation trajectory that
shows the agent searching for a better partition.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402


def _save(fig, out_path: str | Path) -> None:
    """Persist a figure, creating parent directories."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out, dpi=140)
    plt.close(fig)


def plot_training_curves(history: dict[str, list[float]], out_path: str | Path) -> None:
    """2×2 panel: reward, modularity/coupling, losses, exploration diagnostics."""
    it = history["iteration"]
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    axes[0, 0].plot(it, history["mean_return"], color="#c0504d")
    axes[0, 0].set_title("Mean episode return")
    axes[0, 1].plot(it, history["mean_modularity"], color="#4f6fbf", label="modularity")
    axes[0, 1].set_title("Episode-end modularity (perturbed start)")
    twin = axes[0, 1].twinx()
    twin.plot(it, history["mean_coupling"], color="#e08a3c", alpha=0.7, label="coupling")
    twin.set_ylabel("coupling", color="#e08a3c")
    axes[1, 0].plot(it, history["policy_loss"], label="policy")
    axes[1, 0].plot(it, history["value_loss"], label="value")
    axes[1, 0].set_title("PPO losses")
    axes[1, 0].legend()
    axes[1, 1].plot(it, history["entropy"], label="entropy", color="#3c8c5a")
    axes[1, 1].plot(it, history["clip_fraction"], label="clip-fraction", color="#9c4fbf")
    axes[1, 1].set_title("Exploration / trust region")
    axes[1, 1].legend()
    for ax in axes.flat:
        ax.set_xlabel("iteration")
        ax.grid(alpha=0.2)
    _save(fig, out_path)


def plot_metric_comparison(
    rows: dict[str, dict[str, float]],
    out_path: str | Path,
    keys: tuple[str, ...] = ("modularity", "cohesion", "coupling_ratio"),
) -> None:
    """Grouped bars comparing partitions (before/after/oracle) on key metrics."""
    labels = list(rows)
    x = np.arange(len(keys))
    width = 0.8 / max(1, len(labels))
    fig, axis = plt.subplots(figsize=(9, 5.5))
    for i, label in enumerate(labels):
        values = [rows[label].get(k, 0.0) for k in keys]
        axis.bar(x + i * width, values, width, label=label)
    axis.set_xticks(x + width * (len(labels) - 1) / 2)
    axis.set_xticklabels(keys)
    axis.set_title("Architecture metrics by partition")
    axis.legend()
    axis.grid(alpha=0.2, axis="y")
    _save(fig, out_path)


def plot_metric_trajectory(
    trajectory: list[dict[str, float]], out_path: str | Path, best_step: int
) -> None:
    """Per-step modularity / cohesion / coupling_ratio during evaluation search."""
    steps = np.arange(len(trajectory))
    fig, axis = plt.subplots(figsize=(10, 5.5))
    for key, color in (("modularity", "#4f6fbf"), ("cohesion", "#3c8c5a"),
                       ("coupling_ratio", "#c0504d")):
        axis.plot(steps, [t[key] for t in trajectory], label=key, color=color)
    axis.axvline(best_step, ls="--", color="black", alpha=0.6, label=f"best @ {best_step}")
    axis.set_xlabel("evaluation step")
    axis.set_title("Greedy remodularization search (start = real architecture)")
    axis.legend()
    axis.grid(alpha=0.2)
    _save(fig, out_path)
