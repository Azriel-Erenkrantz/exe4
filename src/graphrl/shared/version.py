"""Single source of truth for the project version.

Kept in one tiny module so every layer (SDK, CLI, config writers, report
generator) can import the *same* string instead of re-declaring it — a stray
second copy is exactly the kind of duplication the course standard forbids.
"""

from __future__ import annotations

# Semantic version. Starts at 1.0.0 and increments on significant changes
# (per the BIU RL Course versioning rule).
__version__ = "1.0.0"

# Convenience aliases used by config writers and the report header.
VERSION: str = __version__
VERSION_TUPLE: tuple[int, ...] = tuple(int(p) for p in __version__.split("."))
