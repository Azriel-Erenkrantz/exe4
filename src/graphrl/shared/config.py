"""Configuration loading.

Every tunable lives in ``config/*.json`` (course rule: zero hard-coding). This
module finds the project root and loads/caches those JSON files so no other
module ever needs to know *where* the config lives or re-parse it.
"""

from __future__ import annotations

import json
from functools import cache
from pathlib import Path
from typing import Any


def project_root() -> Path:
    """Return the repository root (the directory that holds ``config/``).

    Walks upward from this file until it finds a ``pyproject.toml`` marker.
    This keeps path resolution independent of the current working directory,
    so the CLI works whether launched from the root or a sub-folder.
    """
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "pyproject.toml").is_file():
            return parent
    # Fallback: assume <root>/src/graphrl/shared/config.py layout.
    return here.parents[3]


def config_dir() -> Path:
    """Absolute path to the ``config/`` directory."""
    return project_root() / "config"


@cache
def load_config(name: str) -> dict[str, Any]:
    """Load and cache ``config/<name>.json`` as a dict.

    Cached because configs are read-only at runtime and may be requested by
    many layers; re-reading the file on every metric computation would be
    wasteful. Call :func:`clear_config_cache` in tests that patch configs.
    """
    path = config_dir() / f"{name}.json"
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def resolve_path(relative: str) -> Path:
    """Resolve a config-declared relative path against the project root."""
    candidate = Path(relative)
    if candidate.is_absolute():
        return candidate
    return project_root() / candidate


def clear_config_cache() -> None:
    """Drop the config cache (used by tests that monkeypatch config files)."""
    load_config.cache_clear()
