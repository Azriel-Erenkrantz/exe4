"""Centralised logging configuration.

A single ``configure_logging`` keeps formatting consistent across SDK, CLI and
training loop instead of each module calling ``logging.basicConfig`` with a
slightly different format (a subtle form of duplication).
"""

from __future__ import annotations

import logging

_CONFIGURED = False
_FORMAT = "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s"


def configure_logging(level: int = logging.INFO) -> None:
    """Install a single root handler with the project format (idempotent)."""
    global _CONFIGURED
    if _CONFIGURED:
        logging.getLogger().setLevel(level)
        return
    logging.basicConfig(level=level, format=_FORMAT, datefmt="%H:%M:%S")
    _CONFIGURED = True


def get_logger(name: str) -> logging.Logger:
    """Return a named logger, ensuring logging is configured first."""
    configure_logging()
    return logging.getLogger(name)
