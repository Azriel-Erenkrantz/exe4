"""Markdown table builders for the report (pure formatting helpers)."""

from __future__ import annotations


def _row(cells: list) -> str:
    """Render one Markdown table row."""
    return "| " + " | ".join(str(c) for c in cells) + " |"


def metric_table(rows: dict[str, dict]) -> str:
    """Before/after/oracle comparison table on the headline metrics."""
    header = ["Partition", "Modularity ↑", "Cohesion ↑", "Coupling (edges) ↓",
              "Coupling ratio ↓", "#Modules"]
    lines = [_row(header), _row(["---"] * len(header))]
    for label in ("before", "after", "louvain", "greedy"):
        if label not in rows:
            continue
        m = rows[label]
        lines.append(_row([
            f"**{label}**", f"{m['modularity']:.4f}", f"{m['cohesion']:.4f}",
            f"{m['coupling']:.1f}", f"{m['coupling_ratio']:.4f}", int(m["num_modules"]),
        ]))
    return "\n".join(lines)


def duplication_table(findings: list[dict]) -> str:
    """Table of sync/async copy-paste twin clusters."""
    if not findings:
        return "_No duplicated sync/async twins detected._"
    lines = [_row(["Module", "Twin pairs", "Examples"]), _row(["---"] * 3)]
    for f in findings:
        examples = ", ".join(f"`{e}`/`{e}_async`" for e in f["examples"])
        lines.append(_row([f"`{f['module']}`", f["twin_count"], examples]))
    return "\n".join(lines)


def bottleneck_table(findings: list[dict]) -> str:
    """Table of betweenness bottleneck nodes."""
    lines = [_row(["Node", "Betweenness", "Outlier?"]), _row(["---"] * 3)]
    for f in findings:
        flag = "⚠️ yes" if f["is_outlier"] else "no"
        lines.append(_row([f"`{f['node']}`", f["betweenness"], flag]))
    return "\n".join(lines)


def god_module_table(findings: list[dict]) -> str:
    """Table of oversized (god) modules."""
    if not findings:
        return "_No god-modules above threshold._"
    lines = [_row(["Module", "Members"]), _row(["---"] * 2)]
    for f in findings:
        lines.append(_row([f"`{f['module']}`", f["members"]]))
    return "\n".join(lines)


def coupling_table(findings: list[dict]) -> str:
    """Table of heaviest cross-module coupling pairs."""
    lines = [_row(["Module pair", "Cross weight"]), _row(["---"] * 2)]
    for f in findings:
        a, b = f["modules"]
        lines.append(_row([f"`{a}` ↔ `{b}`", f["weight"]]))
    return "\n".join(lines)


def token_table(tokens: dict) -> str:
    """Two-part table: ingested source + L1/L2/L3 progressive-disclosure tiers."""
    src, tiers = tokens["source"], tokens["tiers"]
    lines = [
        _row(["Quantity", "Value"]), _row(["---", "---"]),
        _row(["Skills source files ingested", src["files"]]),
        _row(["Skills source characters", f"{src['chars']:,}"]),
        _row(["**Estimated input tokens (GRAPHIFY)**", f"**{src['tokens']:,}**"]),
        _row(["Catalog skills (SKILL.md)", tiers["skills"]]),
        _row(["L1 metadata tokens (always loaded)", f"{tiers['l1_metadata']:,}"]),
        _row(["L2 instruction tokens", f"{tiers['l2_instructions']:,}"]),
        _row(["L3 resource tokens", f"{tiers['l3_resources']:,}"]),
        _row(["Full naive load tokens", f"{tiers['full_load']:,}"]),
        _row(["**Progressive-disclosure saving**", f"**{tiers['progressive_saving_pct']:.1f}%**"]),
    ]
    return "\n".join(lines)
