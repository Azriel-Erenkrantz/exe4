"""Centralised gatekeeper for *all* outbound API/network calls.

The course architecture mandates that no module call an external service
directly: rate-limiting, retry/back-off and logging must be enforced in one
place so they cannot drift or be forgotten. Excess traffic is *queued*
(callers block until a slot frees) rather than dropped.

This project is offline-first, so the only real consumers are the Stage-1
``git clone`` and optional ClawHub lookups — but routing them through here keeps
the architecture honest and makes the policy testable.
"""

from __future__ import annotations

import time
from collections import deque
from collections.abc import Callable
from typing import Any, TypeVar

from graphrl.shared.config import load_config
from graphrl.shared.logging_setup import get_logger

T = TypeVar("T")
logger = get_logger(__name__)


class ApiGatekeeper:
    """Rate-limited, retrying, logging proxy for external calls.

    Args:
        provider: key into ``config/rate_limits.json`` → ``providers``.
        sleep: injected sleep (tests pass a no-op to avoid real delays).
        clock: injected monotonic clock (tests pass a fake to control time).
    """

    def __init__(
        self,
        provider: str = "default",
        *,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        """Load the provider's rate-limit policy and init the sliding window."""
        cfg = load_config("rate_limits")
        merged = dict(cfg["default"])
        merged.update(cfg.get("providers", {}).get(provider, {}))
        self.provider = provider
        self.max_per_min: int = int(merged["max_calls_per_minute"])
        self.max_retries: int = int(merged["max_retries"])
        self.backoff_base: float = float(merged["backoff_base_seconds"])
        self.backoff_max: float = float(merged["backoff_max_seconds"])
        self._sleep = sleep
        self._clock = clock
        self._window: deque[float] = deque()

    def _throttle(self) -> None:
        """Block until issuing one more call respects the per-minute budget."""
        now = self._clock()
        while self._window and now - self._window[0] >= 60.0:
            self._window.popleft()
        if len(self._window) >= self.max_per_min:
            wait = 60.0 - (now - self._window[0])
            if wait > 0:
                logger.info("Gatekeeper[%s] queueing for %.2fs", self.provider, wait)
                self._sleep(wait)
            self._window.popleft()
        self._window.append(self._clock())

    def call(self, func: Callable[..., T], *args: Any, **kwargs: Any) -> T:
        """Run ``func(*args, **kwargs)`` under rate-limit + retry/back-off."""
        attempt = 0
        while True:
            self._throttle()
            try:
                logger.debug("Gatekeeper[%s] calling %s", self.provider, func.__name__)
                return func(*args, **kwargs)
            except Exception as exc:  # noqa: BLE001 — gatekeeper retries any failure
                attempt += 1
                if attempt > self.max_retries:
                    logger.error(
                        "Gatekeeper[%s] gave up after %d retries: %s",
                        self.provider, self.max_retries, exc,
                    )
                    raise
                backoff = min(self.backoff_base * (2 ** (attempt - 1)), self.backoff_max)
                logger.warning(
                    "Gatekeeper[%s] retry %d/%d in %.2fs (%s)",
                    self.provider, attempt, self.max_retries, backoff, exc,
                )
                self._sleep(backoff)
