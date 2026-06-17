"""Render the README research report from results + Markdown templates.

Reads the ordered ``assets/report/*.md`` templates, substitutes every
``%%placeholder%%`` from the results-derived context, concatenates, and writes
``README.md``. Token substitution (not ``str.format``) is used so the embedded
code samples — which legitimately contain ``{`` and ``}`` — pass through intact.
"""

from __future__ import annotations

import re
from pathlib import Path

from graphrl.report.context import build_context
from graphrl.shared.config import project_root
from graphrl.shared.logging_setup import get_logger

logger = get_logger(__name__)
_LEFTOVER = re.compile(r"%%[a-z0-9_]+%%")


def templates_dir() -> Path:
    """Directory holding the ordered Markdown report templates."""
    return project_root() / "assets" / "report"


def render_readme(results: dict, output_path: str | Path | None = None) -> str:
    """Render and write the README; return the rendered Markdown text."""
    context = build_context(results)
    parts: list[str] = []
    for template in sorted(templates_dir().glob("*.md")):
        text = template.read_text(encoding="utf-8")
        for key, value in context.items():
            text = text.replace(f"%%{key}%%", value)
        leftovers = set(_LEFTOVER.findall(text))
        if leftovers:
            logger.warning("Template %s has unresolved placeholders: %s", template.name, leftovers)
        parts.append(text.rstrip())

    readme = "\n\n".join(parts) + "\n"
    out = Path(output_path) if output_path else project_root() / "README.md"
    out.write_text(readme, encoding="utf-8")
    logger.info("Wrote report: %s (%d chars)", out, len(readme))
    return readme
