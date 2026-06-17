"""Assemble and persist the machine-readable pipeline results.

``results.json`` is the single source of truth the README report renders from,
so the numbers in the report can never drift from what the pipeline actually
produced. Keeping assembly here (not in the report writer) preserves the SDK
boundary: the report layer only formats, it never computes.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from graphrl.constants import EPS
from graphrl.shared.version import __version__


def _improvements(before: dict, after: dict, oracle: dict) -> dict[str, float]:
    """Derive headline deltas + the fraction of oracle headroom captured."""
    d_mod = after["modularity"] - before["modularity"]
    ceiling = max(o["modularity"] for o in oracle.values())
    headroom = ceiling - before["modularity"]
    coup_before = before["coupling"]
    return {
        "modularity_delta": round(d_mod, 4),
        "modularity_pct": round(100.0 * d_mod / (abs(before["modularity"]) + EPS), 2),
        "cohesion_delta": round(after["cohesion"] - before["cohesion"], 4),
        "coupling_reduction": round(coup_before - after["coupling"], 2),
        "coupling_reduction_pct": round(100.0 * (1.0 - after["coupling"] / (coup_before + EPS)), 2),
        "oracle_ceiling_modularity": round(ceiling, 4),
        "headroom_captured_pct": round(100.0 * d_mod / (headroom + EPS), 2),
    }


def assemble_results(
    graph_meta: dict,
    node_counts: dict,
    metric_rows: dict[str, dict],
    history: dict[str, list[float]],
    eval_info: dict,
    bugs: dict,
    token_report: dict,
    vaults: dict,
    figures: dict,
    bottlenecks: list[dict],
) -> dict[str, Any]:
    """Bundle every artefact reference + number into one results dict."""
    oracle = {k: v for k, v in metric_rows.items() if k in ("louvain", "greedy")}
    return {
        "version": __version__,
        "graph": {**graph_meta, **node_counts},
        "metrics": metric_rows,
        "improvements": _improvements(metric_rows["before"], metric_rows["after"], oracle),
        "evaluation": eval_info,
        "training": {
            "iterations": len(history["iteration"]),
            "final_mean_return": (
                round(history["mean_return"][-1], 3) if history["mean_return"] else None
            ),
            "history": history,
        },
        "bottlenecks": bottlenecks,
        "bugs": bugs,
        "tokens": token_report,
        "vaults": vaults,
        "figures": figures,
    }


def save_results(results: dict, path: str | Path) -> Path:
    """Write ``results.json`` (pretty-printed) and return its path."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    return out
