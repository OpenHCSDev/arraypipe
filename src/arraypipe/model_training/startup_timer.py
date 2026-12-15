from __future__ import annotations

import sys
import time
from collections.abc import Callable
from typing import ClassVar, Protocol


class _CompileCacheMetricsReader(Protocol):
    def metrics(self) -> object: ...
    def since(self, seen: object) -> str: ...


class _NoOpCompileCacheMetricsReader:
    def metrics(self) -> object:
        return ()

    def since(self, seen: object) -> str:
        del seen
        return ""


_NO_OP_READER = _NoOpCompileCacheMetricsReader()


def _default_compile_cache_factory() -> _CompileCacheMetricsReader:
    return _NO_OP_READER


class StartupPhaseTimer:
    """Uniform `[<label>-startup]` wall-clock phase timer shared across training runs."""

    _process: ClassVar[StartupPhaseTimer | None] = None
    _compile_cache_factory: ClassVar[Callable[[], _CompileCacheMetricsReader]] = (
        _default_compile_cache_factory
    )

    @classmethod
    def register_compile_cache_factory(
        cls,
        factory: Callable[[], _CompileCacheMetricsReader],
    ) -> None:
        cls._compile_cache_factory = factory

    @classmethod
    def process(cls) -> StartupPhaseTimer:
        """Return the process-wide startup timer so phases share one monotonic clock."""
        if cls._process is None:
            cls._process = cls(label="launch")
        return cls._process

    def __init__(self, *, label: str) -> None:
        self.label = str(label)
        self.started_at = time.monotonic()
        self._cursor = self.started_at
        self.phases: dict[str, float] = {}
        self._compile_cache = type(self)._compile_cache_factory()
        self._compile_seen = self._compile_cache.metrics()

    def log(self, phase: str, started_at: float, detail: str = "") -> float:
        now = time.monotonic()
        elapsed = now - float(started_at)
        total = now - self.started_at
        self.phases[phase] = elapsed
        compiled = self._compile_cache.since(self._compile_seen)
        self._compile_seen = self._compile_cache.metrics()
        notes = [note for note in (detail, compiled) if note]
        suffix = f" ({'; '.join(notes)})" if notes else ""
        print(
            f"[{self.label}-startup] {phase}: {elapsed:.2f}s (total {total:.2f}s){suffix}",
            file=sys.stderr,
            flush=True,
        )
        return elapsed

    def mark(self, phase: str, detail: str = "") -> float:
        elapsed = self.log(phase, self._cursor, detail=detail)
        self._cursor = time.monotonic()
        return elapsed
