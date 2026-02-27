"""Token-bucket style rate limiting: 30/min, 300/hour. Thread-safe."""

import threading
import time
from dataclasses import dataclass, field


@dataclass
class LimiterState:
    """Current state of the rate limiter for status tool."""

    minute_remaining: int = 0
    minute_reset_at: float = 0.0
    hour_remaining: int = 0
    hour_reset_at: float = 0.0


class RateLimiter:
    """Hard limits: 30 requests per minute, 300 per hour."""

    PER_MINUTE = 30
    PER_HOUR = 300

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._minute_times: list[float] = []
        self._hour_times: list[float] = []

    def _prune(self, now: float) -> None:
        self._minute_times = [t for t in self._minute_times if now - t < 60]
        self._hour_times = [t for t in self._hour_times if now - t < 3600]

    def acquire(self) -> float:
        """
        Record one request and return seconds to wait (0 if allowed).
        Caller should sleep(ret) if ret > 0 then retry or surface error.
        """
        with self._lock:
            now = time.monotonic()
            self._prune(now)

            wait = 0.0

            if len(self._minute_times) >= self.PER_MINUTE:
                # Wait until oldest minute request expires
                wait = max(wait, 60 - (now - self._minute_times[0]))

            if len(self._hour_times) >= self.PER_HOUR:
                wait = max(wait, 3600 - (now - self._hour_times[0]))

            if wait > 0:
                return wait

            self._minute_times.append(now)
            self._hour_times.append(now)
            return 0.0

    def state(self) -> LimiterState:
        """Return current limiter state for rate_limit_status tool."""
        with self._lock:
            now = time.monotonic()
            self._prune(now)
            minute_remaining = max(0, self.PER_MINUTE - len(self._minute_times))
            hour_remaining = max(0, self.PER_HOUR - len(self._hour_times))
            minute_reset = self._minute_times[0] + 60 - now if self._minute_times else 0.0
            hour_reset = self._hour_times[0] + 3600 - now if self._hour_times else 0.0
            return LimiterState(
                minute_remaining=minute_remaining,
                minute_reset_at=now + minute_reset if minute_remaining == 0 else 0.0,
                hour_remaining=hour_remaining,
                hour_reset_at=now + hour_reset if hour_remaining == 0 else 0.0,
            )
