"""Stage-4 token & resource accounting for the Skills module.

Estimates (a) how many tokens of Skills source GRAPHIFY ingests, and (b) the
three-tier progressive-disclosure footprint — L1 metadata (always loaded) vs
L2 instructions vs L3 resource scripts — to quantify the "context-window
funnel" savings the brief asks about. Token counts use the standard ~4-chars/
token heuristic (no network tokenizer call needed).
"""

from __future__ import annotations

import math
from pathlib import Path

from graphrl.constants import CHARS_PER_TOKEN


def estimate_tokens(text: str) -> int:
    """Heuristic token count (~4 chars/token for English + code)."""
    return math.ceil(len(text) / CHARS_PER_TOKEN)


def split_frontmatter(text: str) -> tuple[str, str]:
    """Return (frontmatter, body); frontmatter is '' when none is present."""
    if text.startswith("---"):
        parts = text.split("---", 2)
        if len(parts) >= 3:
            return parts[1], parts[2]
    return "", text


def source_tokens(files: list[Path]) -> dict[str, int]:
    """Total tokens, characters and file count for the analysed source files."""
    chars = 0
    for path in files:
        try:
            chars += len(path.read_text(encoding="utf-8"))
        except OSError:
            continue
    return {"files": len(files), "chars": chars, "tokens": math.ceil(chars / CHARS_PER_TOKEN)}


def skill_tier_tokens(skills_dir: Path) -> dict[str, int]:
    """L1/L2/L3 token footprint across the catalog's SKILL.md files + scripts."""
    l1 = l2 = l3 = skills = 0
    for skill_md in skills_dir.rglob("SKILL.md"):
        skills += 1
        front, body = split_frontmatter(skill_md.read_text(encoding="utf-8"))
        l1 += estimate_tokens(front)
        l2 += estimate_tokens(body)
        for resource in skill_md.parent.iterdir():
            if resource.is_file() and resource.name != "SKILL.md":
                try:
                    l3 += estimate_tokens(resource.read_text(encoding="utf-8"))
                except (OSError, UnicodeDecodeError):
                    continue
    full = l1 + l2 + l3
    saving = 1.0 - (l1 / full) if full else 0.0
    return {
        "skills": skills, "l1_metadata": l1, "l2_instructions": l2,
        "l3_resources": l3, "full_load": full,
        "progressive_saving_pct": round(100.0 * saving, 2),
    }
