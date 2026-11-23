from llmgw.gateway.breaker import CLOSED, HALF_OPEN, OPEN, CircuitBreaker


class FakeClock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


def test_opens_after_threshold_and_recovers_through_half_open():
    clock = FakeClock()
    b = CircuitBreaker(failure_threshold=3, cooldown_s=5, clock=clock)
    for _ in range(2):
        assert b.allow()
        b.record_failure()
    assert b.state == CLOSED
    b.record_failure()
    assert b.state == OPEN
    assert not b.allow()  # fail fast during cooldown

    clock.t = 5.0
    assert b.allow()  # one trial request
    assert b.state == HALF_OPEN
    assert not b.allow()  # only one at a time
    b.record_success()
    assert b.state == CLOSED and b.allow()


def test_failed_trial_reopens():
    clock = FakeClock()
    b = CircuitBreaker(failure_threshold=1, cooldown_s=2, clock=clock)
    b.record_failure()
    clock.t = 2.0
    assert b.allow()
    b.record_failure()
    assert b.state == OPEN
    clock.t = 3.0
    assert not b.allow()


def test_success_resets_the_failure_count():
    b = CircuitBreaker(failure_threshold=3)
    b.record_failure()
    b.record_failure()
    b.record_success()
    b.record_failure()
    b.record_failure()
    assert b.state == CLOSED
