"""A token bucket that keeps us under the SEC's limit of 10 requests a second.

Tokens refill at `rate` per second up to `capacity`; each request takes one, waiting if none is
left. The capacity matters as much as the rate: with capacity 10 and rate 10, a client that sat idle
for a second can send 10 requests at once and 10 more over the next second, which is 20 inside one
second. Capacity 1 means requests are simply spaced 1/rate apart, so no one-second window ever holds
more than `rate` of them. That's the default, and the reason the SEC's limit can't be crossed.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable


class TokenBucket:
    def __init__(
        self,
        rate: float,
        capacity: float = 1.0,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        if rate <= 0 or capacity < 1:
            raise ValueError("rate must be positive and capacity at least 1")
        self.rate, self.capacity = rate, capacity
        self._clock, self._sleep = clock, sleep
        self._tokens = capacity
        self._last = clock()
        self._lock = threading.Lock()

    def acquire(self) -> float:
        """Take one token, sleeping until one is available. Returns how long it waited."""
        with self._lock:
            now = self._clock()
            self._tokens = min(self.capacity, self._tokens + (now - self._last) * self.rate)
            self._last = now
            wait = 0.0 if self._tokens >= 1 else (1 - self._tokens) / self.rate
            # Take the token now, even if it arrives later: the next caller then waits behind us.
            self._tokens -= 1
        if wait:
            self._sleep(wait)
        return wait
