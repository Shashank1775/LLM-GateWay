"""Circuit breaker.

CLOSED     normal; count consecutive failures.
OPEN       after `failure_threshold` failures in a row: reject immediately for
           `cooldown_s` (don't wait on timeouts from something that's down).
HALF_OPEN  after the cooldown: let exactly one trial request through. Success
           closes the circuit; failure opens it again.

Used for model backends and for Redis.
"""
from __future__ import annotations

import time
from collections.abc import Callable

CLOSED, OPEN, HALF_OPEN = "closed", "open", "half_open"


class CircuitBreaker:
    def __init__(
        self,
        failure_threshold: int = 5,
        cooldown_s: float = 5.0,
        clock: Callable[[], float] = time.monotonic,
    ):
        self.failure_threshold = failure_threshold
        self.cooldown_s = cooldown_s
        self.clock = clock
        self.state = CLOSED
        self.failures = 0
        self.opened_at = 0.0
        self._trial_in_flight = False

    def allow(self) -> bool:
        if self.state == CLOSED:
            return True
        if self.state == OPEN:
            if self.clock() - self.opened_at < self.cooldown_s:
                return False
            self.state = HALF_OPEN
            self._trial_in_flight = False
        if self._trial_in_flight:  # HALF_OPEN: one trial at a time
            return False
        self._trial_in_flight = True
        return True

    def record_success(self) -> None:
        self.state = CLOSED
        self.failures = 0
        self._trial_in_flight = False

    def record_failure(self) -> None:
        if self.state == HALF_OPEN:
            self._open()
            return
        self.failures += 1
        if self.failures >= self.failure_threshold:
            self._open()

    def _open(self) -> None:
        self.state = OPEN
        self.opened_at = self.clock()
        self._trial_in_flight = False
