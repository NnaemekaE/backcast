"""A thread-safe token bucket. asofkit uses it to stay at or under 2 requests per second."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable

DEFAULT_RATE_PER_SECOND = 2.0


class TokenBucket:
    """Classic token bucket.

    `rate` tokens are added per second up to `capacity`. Each request takes one token and
    waits when none is left. With capacity 1 there are no bursts, so any window of length
    w seconds holds at most floor(w * rate) + 1 requests.
    """

    def __init__(
        self,
        rate: float = DEFAULT_RATE_PER_SECOND,
        capacity: float = 1.0,
        *,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        if rate <= 0:
            raise ValueError("rate must be positive")
        if capacity < 1:
            raise ValueError("capacity must be at least 1")
        self.rate = float(rate)
        self.capacity = float(capacity)
        self._clock = clock
        self._sleep = sleep
        self._tokens = float(capacity)
        self._last = clock()
        self._lock = threading.Lock()

    def _refill(self) -> None:
        now = self._clock()
        elapsed = max(0.0, now - self._last)
        self._tokens = min(self.capacity, self._tokens + elapsed * self.rate)
        self._last = now

    def acquire(self) -> float:
        """Take one token, sleeping if needed. Returns the seconds spent waiting."""
        waited = 0.0
        with self._lock:
            self._refill()
            while self._tokens < 1.0:
                need = (1.0 - self._tokens) / self.rate
                self._sleep(need)
                waited += need
                self._refill()
            self._tokens -= 1.0
        return waited


_SHARED: dict[float, TokenBucket] = {}
_SHARED_LOCK = threading.Lock()


def shared_bucket(rate: float = DEFAULT_RATE_PER_SECOND) -> TokenBucket:
    """One process-wide bucket per rate, so several clients cannot add up past the limit."""
    with _SHARED_LOCK:
        bucket = _SHARED.get(rate)
        if bucket is None:
            bucket = TokenBucket(rate)
            _SHARED[rate] = bucket
        return bucket
