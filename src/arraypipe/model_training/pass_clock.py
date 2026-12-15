"""Per-forward wall-clock timing with a replayable clock for probe evaluations.

Backbones can sense how long the current forward has run and feed it into the residual stream.
`PassClock.stopwatch()` hands out the stopwatch of whichever clock is active: live time in
training and serving, or a held clock that replays its first evaluation's readings so repeated
evaluations of the same weights see identical time.

Device backends (such as CUDA) can register a synchronization callback via
`PassClock.set_synchronize(...)` so elapsed wall time measures device execution rather than
asynchronous kernel launch without importing backend libraries here.
"""
from __future__ import annotations

import time
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterator
from contextlib import contextmanager


def _noop_synchronize() -> None:
    return None


_DEFAULT_SYNCHRONIZE: Callable[[], None] = _noop_synchronize


def _default_synchronize() -> None:
    _DEFAULT_SYNCHRONIZE()


class PassStopwatch(ABC):
    """Milliseconds since one looped forward started."""

    @abstractmethod
    def elapsed_ms(self) -> float: ...


class LivePassStopwatch(PassStopwatch):
    """Reads synchronized `time.perf_counter()` against the instant the forward started."""

    def __init__(self, synchronize: Callable[[], None] = _default_synchronize) -> None:
        self._synchronize = synchronize
        self._synchronize()
        self._started = time.perf_counter()

    def elapsed_ms(self) -> float:
        self._synchronize()
        return round(max(0.0, (time.perf_counter() - self._started) * 1000.0), 4)


class HeldPassStopwatch(LivePassStopwatch):
    """A live stopwatch whose readings the held clock records once and replays afterwards."""

    def __init__(
        self,
        clock: HeldPassClock,
        synchronize: Callable[[], None] = _default_synchronize,
    ) -> None:
        super().__init__(synchronize)
        self._clock = clock

    def elapsed_ms(self) -> float:
        return self._clock.replay_or_record(super().elapsed_ms)


class PassClock(ABC):
    """Source of the stopwatches looped forwards start."""

    @abstractmethod
    def start(self) -> PassStopwatch: ...

    @classmethod
    def stopwatch(cls) -> PassStopwatch:
        return _ACTIVE_PASS_CLOCK.start()

    @classmethod
    def set_synchronize(cls, synchronize: Callable[[], None]) -> None:
        global _DEFAULT_SYNCHRONIZE
        _DEFAULT_SYNCHRONIZE = synchronize


class LivePassClock(PassClock):
    def __init__(self, synchronize: Callable[[], None] = _default_synchronize) -> None:
        self._synchronize = synchronize

    def start(self) -> PassStopwatch:
        return LivePassStopwatch(self._synchronize)


class HeldPassClock(PassClock):
    """Records the k-th reading of its first activation and returns it for the k-th reading of every
    later activation; readings past the recorded ones are recorded live."""

    def __init__(self, synchronize: Callable[[], None] = _default_synchronize) -> None:
        self._synchronize = synchronize
        self._readings: list[float] = []
        self._cursor = 0

    def start(self) -> PassStopwatch:
        return HeldPassStopwatch(self, self._synchronize)

    def replay_or_record(self, read_live: Callable[[], float]) -> float:
        if self._cursor == len(self._readings):
            self._readings.append(read_live())
        reading = self._readings[self._cursor]
        self._cursor += 1
        return reading

    @contextmanager
    def active(self) -> Iterator[None]:
        global _ACTIVE_PASS_CLOCK
        self._cursor = 0
        previous = _ACTIVE_PASS_CLOCK
        _ACTIVE_PASS_CLOCK = self
        try:
            yield
        finally:
            _ACTIVE_PASS_CLOCK = previous


_ACTIVE_PASS_CLOCK: PassClock = LivePassClock()


__all__ = [
    "HeldPassClock",
    "HeldPassStopwatch",
    "LivePassClock",
    "LivePassStopwatch",
    "PassClock",
    "PassStopwatch",
]
