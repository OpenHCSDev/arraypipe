"""The one reader of wall-clock time inside looped forwards.

Metacognitive backbones sense how long the current forward has run (`TimeBudgetReading`) and feed it
into the residual stream. That makes a forward a function of GPU latency. `PassClock.stopwatch()`
hands out the stopwatch of whichever clock is active: live time in training and serving, or a held
clock that replays its first evaluation's readings so repeated evaluations of the same weights see
identical time (`LiveCurvatureLrProbe`).
"""
from __future__ import annotations

import time
from abc import ABC, abstractmethod
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar


class PassStopwatch(ABC):
    """Milliseconds since one looped forward started."""

    @abstractmethod
    def elapsed_ms(self) -> float: ...


class LivePassStopwatch(PassStopwatch):
    """Reads `time.perf_counter()` against the instant the forward started."""

    def __init__(self) -> None:
        self._started = time.perf_counter()

    def elapsed_ms(self) -> float:
        return round(max(0.0, (time.perf_counter() - self._started) * 1000.0), 4)


class HeldPassStopwatch(LivePassStopwatch):
    """A live stopwatch whose readings the held clock records once and replays afterwards."""

    def __init__(self, clock: HeldPassClock) -> None:
        super().__init__()
        self._clock = clock

    def elapsed_ms(self) -> float:
        return self._clock.replay(super().elapsed_ms())


class PassClock(ABC):
    """Source of the stopwatches looped forwards start."""

    @abstractmethod
    def start(self) -> PassStopwatch: ...

    @classmethod
    def stopwatch(cls) -> PassStopwatch:
        return _ACTIVE_PASS_CLOCK.get().start()


class LivePassClock(PassClock):
    def start(self) -> PassStopwatch:
        return LivePassStopwatch()


class HeldPassClock(PassClock):
    """Records the k-th reading of its first activation and returns it for the k-th reading of every
    later activation; readings past the recorded ones are recorded live."""

    def __init__(self) -> None:
        self._readings: list[float] = []
        self._cursor = 0

    def start(self) -> PassStopwatch:
        return HeldPassStopwatch(self)

    def replay(self, live_ms: float) -> float:
        if self._cursor == len(self._readings):
            self._readings.append(live_ms)
        reading = self._readings[self._cursor]
        self._cursor += 1
        return reading

    @contextmanager
    def active(self) -> Iterator[None]:
        self._cursor = 0
        token = _ACTIVE_PASS_CLOCK.set(self)
        try:
            yield
        finally:
            _ACTIVE_PASS_CLOCK.reset(token)


_ACTIVE_PASS_CLOCK: ContextVar[PassClock] = ContextVar("active_pass_clock", default=LivePassClock())
