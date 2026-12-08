from __future__ import annotations

import threading
import time

import pytest

from asofkit.ratelimit import TokenBucket


class FakeClock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now

    def sleep(self, s: float) -> None:
        self.now += s


def test_two_per_second_without_bursts() -> None:
    clock = FakeClock()
    bucket = TokenBucket(rate=2.0, clock=clock, sleep=clock.sleep)
    stamps = []
    for _ in range(11):
        bucket.acquire()
        stamps.append(clock.now)
    assert stamps[-1] == pytest.approx(5.0)
    # Any half-open one-second window holds at most two requests.
    for start in stamps:
        assert sum(1 for s in stamps if start <= s < start + 1.0) <= 2


def test_idle_time_refills_only_to_capacity() -> None:
    clock = FakeClock()
    bucket = TokenBucket(rate=2.0, clock=clock, sleep=clock.sleep)
    bucket.acquire()
    clock.now += 100.0
    assert bucket.acquire() == 0.0
    assert bucket.acquire() == pytest.approx(0.5)


def test_rejects_bad_parameters() -> None:
    with pytest.raises(ValueError):
        TokenBucket(rate=0)
    with pytest.raises(ValueError):
        TokenBucket(rate=1, capacity=0.5)


def test_threads_share_the_limit() -> None:
    bucket = TokenBucket(rate=100.0)
    stamps: list[float] = []
    lock = threading.Lock()

    def work() -> None:
        for _ in range(10):
            bucket.acquire()
            with lock:
                stamps.append(time.monotonic())

    threads = [threading.Thread(target=work) for _ in range(4)]
    t0 = time.monotonic()
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    # 40 tokens at 100 per second with one token up front take at least 0.39 seconds.
    assert time.monotonic() - t0 >= 0.38
    assert len(stamps) == 40
