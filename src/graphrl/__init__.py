"""graphrl — Reverse-engineering & RL remodularization of PythonClaw Skills.

Top-level package for BIU RL Course Assignment 04. Business logic is reached
through :mod:`graphrl.sdk`; the CLI is only a thin delegating shell.
"""

from __future__ import annotations

from graphrl.shared.version import __version__

__all__ = ["__version__"]
