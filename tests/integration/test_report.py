"""Integration test: render the README from the real results.json + templates."""

import json

import pytest

from graphrl.report.builder import render_readme, templates_dir
from graphrl.report.tables import metric_table, token_table
from graphrl.shared.config import project_root


def _rows():
    def m(q, coh, coup, cr, nm):
        return {"modularity": q, "cohesion": coh, "coupling": coup,
                "coupling_ratio": cr, "num_modules": nm}

    return {"before": m(0.5, 0.8, 40, 0.2, 5), "after": m(0.6, 0.9, 20, 0.1, 6),
            "louvain": m(0.7, 0.9, 10, 0.05, 7), "greedy": m(0.68, 0.9, 12, 0.06, 7)}


def test_metric_table_renders():
    table = metric_table(_rows())
    assert "Modularity" in table and "**before**" in table and "0.5000" in table


def test_token_table_renders():
    tokens = {
        "source": {"files": 3, "chars": 100, "tokens": 25},
        "tiers": {"skills": 2, "l1_metadata": 50, "l2_instructions": 100,
                  "l3_resources": 200, "full_load": 350, "progressive_saving_pct": 85.7},
    }
    assert "Estimated input tokens" in token_table(tokens)


def test_render_readme_no_leftovers(tmp_path):
    results_path = project_root() / "results" / "results.json"
    if not results_path.exists():
        pytest.skip("results.json not generated yet (run `graphrl all`)")
    results = json.loads(results_path.read_text(encoding="utf-8"))
    text = render_readme(results, tmp_path / "README.md")
    assert "%%" not in text
    assert "Bug Report" in text and "Metric & Ablation Analysis" in text
    assert templates_dir().exists()
