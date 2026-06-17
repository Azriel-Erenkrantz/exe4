"""Build the flat placeholder context the README templates are rendered with.

Every ``%%key%%`` token in ``assets/report/*.md`` maps to one entry here. The
numbers come straight from ``results.json`` (and the JSON configs), so the prose
can never claim a figure the pipeline did not produce.
"""

from __future__ import annotations

from pathlib import Path

from graphrl.report import tables
from graphrl.shared.config import load_config, project_root


def _rel(path: str) -> str:
    """Project-relative POSIX path for Markdown image embeds."""
    return Path(path).resolve().relative_to(project_root()).as_posix()


def _metric_ctx(results: dict) -> dict[str, str]:
    """Metric + improvement placeholders."""
    b, a = results["metrics"]["before"], results["metrics"]["after"]
    imp = results["improvements"]
    return {
        "mod_before": f"{b['modularity']:.4f}", "mod_after": f"{a['modularity']:.4f}",
        "coh_before": f"{b['cohesion']:.4f}", "coh_after": f"{a['cohesion']:.4f}",
        "coup_before": str(int(b["coupling"])), "coup_after": str(int(a["coupling"])),
        "coupr_before": f"{b['coupling_ratio']:.4f}", "coupr_after": f"{a['coupling_ratio']:.4f}",
        "mods_before": str(int(b["num_modules"])), "mods_after": str(int(a["num_modules"])),
        "louvain_mod": f"{results['metrics']['louvain']['modularity']:.4f}",
        "greedy_mod": f"{results['metrics']['greedy']['modularity']:.4f}",
        "mod_delta": f"{imp['modularity_delta']:+.4f}", "mod_pct": f"{imp['modularity_pct']:+.2f}",
        "coh_delta": f"{imp['cohesion_delta']:+.4f}",
        "coup_reduction": f"{imp['coupling_reduction']:.0f}",
        "coup_reduction_pct": f"{imp['coupling_reduction_pct']:.1f}",
        "oracle_ceiling": f"{imp['oracle_ceiling_modularity']:.4f}",
        "headroom_pct": f"{imp['headroom_captured_pct']:.1f}",
    }


def _config_ctx(results: dict) -> dict[str, str]:
    """Graph stats + PPO/env hyper-parameter placeholders."""
    ppo, env = load_config("ppo"), load_config("env")
    graph, ev = results["graph"], results["evaluation"]
    kinds = graph["node_kinds"]
    return {
        "version": results["version"], "n_modules_nodes": str(kinds.get("module", 0)),
        "n_classes": str(kinds.get("class", 0)), "n_functions": str(kinds.get("function", 0)),
        "n_nodes": str(sum(kinds.values())), "edge_count": str(graph["edge_count"]),
        "members": str(graph["members"]), "file_count": str(graph.get("file_count", "?")),
        "clip_eps": str(ppo["clip_epsilon"]), "gae_lambda": str(ppo["gae_lambda"]),
        "gamma": str(ppo["gamma"]), "lr": str(ppo["learning_rate"]),
        "hidden": str(ppo["hidden_dim"]),
        "rollout_steps": str(ppo["rollout_steps"]), "ppo_epochs": str(ppo["ppo_epochs"]),
        "train_iters": str(results["training"]["iterations"]),
        "final_return": str(results["training"]["final_mean_return"]),
        "alpha": str(env["reward_weights"]["alpha_modularity"]),
        "beta": str(env["reward_weights"]["beta_cohesion"]),
        "gamma_coup": str(env["reward_weights"]["gamma_coupling"]),
        "reward_scale": str(env["reward_scale"]), "max_steps": str(env["max_steps"]),
        "best_step": str(ev["best_step"]), "eval_steps": str(ev["eval_steps"]),
        "restarts": str(ev["restarts"]),
    }


def _token_ctx(results: dict) -> dict[str, str]:
    """Stage-4 token placeholders."""
    src, tiers = results["tokens"]["source"], results["tokens"]["tiers"]
    return {
        "src_tokens": f"{src['tokens']:,}", "src_files": str(src["files"]),
        "n_skills": str(tiers["skills"]), "l1_tokens": f"{tiers['l1_metadata']:,}",
        "full_load_tokens": f"{tiers['full_load']:,}",
        "saving_pct": f"{tiers['progressive_saving_pct']:.1f}",
    }


def build_context(results: dict) -> dict[str, str]:
    """Assemble the complete placeholder→string mapping for the templates."""
    ctx: dict[str, str] = {}
    ctx.update(_metric_ctx(results))
    ctx.update(_config_ctx(results))
    ctx.update(_token_ctx(results))
    ctx.update({f"fig_{k}": _rel(v) for k, v in results["figures"].items()})
    ctx["metric_table"] = tables.metric_table(results["metrics"])
    ctx["duplication_table"] = tables.duplication_table(results["bugs"]["duplication"])
    ctx["bottleneck_table"] = tables.bottleneck_table(results["bugs"]["bottlenecks"])
    ctx["god_module_table"] = tables.god_module_table(results["bugs"]["god_modules"])
    ctx["coupling_table"] = tables.coupling_table(results["bugs"]["coupling_hotspots"])
    ctx["token_table"] = tables.token_table(results["tokens"])
    return ctx
