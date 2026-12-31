"""Unified calibrated pass-clock and backend-delegating replay clock for looped forwards.

`PassClock` defines one single measurement, roofline-normalization, and replay path shared across
all device backends (`CpuPassClock` in pure Python, plus asynchronous stream-event subclasses such
as `CudaEventPassClock`). Every backend measures its own native hardware intervals directly with
zero cross-backend fallbacks:

1. Intervals contaminated by JIT compilation (`not end.is_clean()`) or sub-pass fragments are never
   admitted into the calibrated pass rate.
2. Hardware elapsed durations are normalized to canonical `CANONICAL_SENSE_TOKENS` (64-token)
   1-pass equivalents via `elapsed_ms / pass_units * (64 / max(64, total_tokens))`, eliminating
   batch-size and sequence-padding confounding across training, held-out eval, and batched probes.
3. Once clean inference (`no_grad`) samples are observed, `PassClock` serves that inference rate
   across both `no_grad` and `enable_grad` forwards so autograd backward-tape overhead never shifts
   self-timing supervision relative to inference execution.
4. `HeldPassClock` wraps whichever backend `PassClock` is active when `.active()` is entered,
   recording the active backend's readings on the first pass and replaying them deterministically.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from collections import deque
from collections.abc import Callable, Iterator
from contextlib import contextmanager
import math
import time
from typing import ClassVar

MIN_POSITIVE_PASS_MS: float = 1e-4
CANONICAL_SENSE_TOKENS: int = 64


def _noop_synchronize() -> None:
    return None


def _always_inference() -> bool:
    return True


_DEFAULT_SYNCHRONIZE: Callable[[], None] = _noop_synchronize
_DEFAULT_INFERENCE_PREDICATE: Callable[[], bool] = _always_inference


def _default_synchronize() -> None:
    _DEFAULT_SYNCHRONIZE()


def _validate_hardware_elapsed_ms(raw_ms: float) -> float:
    val = float(raw_ms)
    if not math.isfinite(val) or val < 0.0:
        raise ValueError(f"Hardware pass interval elapsed_ms must be finite and non-negative, got {raw_ms!r}")
    return max(MIN_POSITIVE_PASS_MS, val)


class PassIntervalEnd:
    """Captured end marker of one hardware timing interval (synchronous CPU default; overridden for async events)."""

    def __init__(self, elapsed_ms: float, *, clean: bool = True) -> None:
        self._elapsed_ms = _validate_hardware_elapsed_ms(elapsed_ms)
        self._clean = bool(clean)

    def is_ready(self) -> bool:
        return True

    def is_clean(self) -> bool:
        return self._clean

    def read_ms(self) -> float:
        return self._elapsed_ms


class PassInterval:
    """Active hardware timing interval started at forward entry (CPU `perf_counter_ns` default)."""

    def __init__(self, synchronize: Callable[[], None] = _default_synchronize) -> None:
        self._synchronize = synchronize
        self._synchronize()
        self._started_ns = time.perf_counter_ns()
        self._excluded_ns = 0

    def add_excluded_ns(self, delta_ns: int) -> None:
        if delta_ns > 0:
            self._excluded_ns += int(delta_ns)

    def capture_end(self) -> PassIntervalEnd:
        self._synchronize()
        raw_ns = max(0, (time.perf_counter_ns() - self._started_ns) - self._excluded_ns)
        return PassIntervalEnd(float(raw_ns) * 1e-6, clean=True)


class LivePassStopwatch:
    """Backend-neutral stopwatch routing all pass and per-row measurements through its owning `PassClock`."""

    scales_with_batch_rows: ClassVar[bool] = False

    def __init__(self, clock: PassClock, interval: PassInterval) -> None:
        self._clock: PassClock = clock
        self._interval: PassInterval = interval
        self._calibrated: bool = False
        self._auxiliary_depth: int = 0
        self._auxiliary_tainted: bool = False

    @contextmanager
    def exclude_auxiliary(self) -> Iterator[None]:
        """Exclude training-only auxiliary forks (such as prefix-exit captures) from pass-rate calibration."""
        self._auxiliary_depth += 1
        self._auxiliary_tainted = True
        t0_ns = time.perf_counter_ns()
        try:
            yield
        finally:
            self._auxiliary_depth -= 1
            if self._auxiliary_depth == 0:
                self._interval.add_excluded_ns(max(0, time.perf_counter_ns() - t0_ns))

    def _raw_mark_reader(self) -> Callable[[], float]:
        end = self._interval.capture_end()
        cached: list[float] = []

        def _read() -> float:
            if not cached:
                cached.append(round(end.read_ms(), 4))
            return cached[0]

        return _read

    def mark(self) -> Callable[[], float]:
        reader = self._raw_mark_reader()
        cached: list[float] = []

        def _delivered() -> float:
            if not cached:
                cached.append(self._clock.deliver_reading(reader))
            return cached[0]

        return _delivered

    def elapsed_ms(self) -> float:
        return self.mark()()

    def _compute_canonical(self, *, pass_units: float, calibrate_tokens: int) -> float:
        clean_tokens = max(0, int(calibrate_tokens))
        p_cur = max(1e-3, float(pass_units))
        can_cal = (
            not self._calibrated
            and not self._auxiliary_tainted
            and self._clock.accepts_calibration_window(tokens=clean_tokens, pass_units=p_cur)
        )
        if can_cal:
            self._calibrated = True
            return self._clock.record_and_measure(
                self._interval.capture_end(),
                pass_units=p_cur,
                tokens=clean_tokens,
            )
        return self._clock.estimate_pass_ms(
            pass_units=p_cur,
            tokens=clean_tokens,
            interval=self._interval,
        )

    def _measure_canonical(self, *, pass_units: float, calibrate_tokens: int) -> float:
        return self._clock.deliver_reading(
            lambda: self._compute_canonical(pass_units=pass_units, calibrate_tokens=calibrate_tokens)
        )

    def sense_elapsed_ms(
        self,
        *,
        budget_wall_ms: float = 0.0,
        pass_index: int | float = 1,
        tokens: int = 0,
        batch_rows: int = 1,
    ) -> float:
        del batch_rows
        if budget_wall_ms > 0.0:
            return self.elapsed_ms()
        return self._measure_canonical(pass_units=max(1e-3, float(pass_index)), calibrate_tokens=tokens)

    def row_elapsed_ms(
        self,
        *,
        budget_wall_ms: float = 0.0,
        executed_steps: int | float,
        num_layers: int,
        row_tokens: int,
        batch_rows: int = 1,
        calibrate_tokens: int = 0,
        step_share: float | None = None,
    ) -> float:
        del row_tokens
        clean_rows = max(1, int(batch_rows))
        resolved_share = -1.0 if step_share is None else float(step_share)
        row_share = (1.0 / float(clean_rows)) if resolved_share < 0.0 else max(0.0, resolved_share)
        if budget_wall_ms > 0.0:
            return round(max(MIN_POSITIVE_PASS_MS, self.elapsed_ms() * row_share), 4)
        p_units = max(1e-3, float(executed_steps) / float(max(1, int(num_layers))))
        return self._measure_canonical(pass_units=p_units, calibrate_tokens=calibrate_tokens)


HeldPassStopwatch = LivePassStopwatch


class PassClock(ABC):
    """Unified calibrated pass-clock contract shared across first-class CPU and accelerator backends."""

    CANONICAL_SENSE_TOKENS: ClassVar[int] = CANONICAL_SENSE_TOKENS
    MIN_CALIBRATION_TOKENS: ClassVar[int] = CANONICAL_SENSE_TOKENS // 2
    MIN_CALIBRATION_PASSES: ClassVar[float] = 1.0
    MEDIAN_WINDOW: ClassVar[int] = 5
    EMA_ALPHA: ClassVar[float] = 0.15

    def __init__(self) -> None:
        self._pending: deque[tuple[float, int, bool, PassIntervalEnd]] = deque(maxlen=64)
        self._recent_ms_per_pass: dict[bool, deque[float]] = {}
        self._ema_ms_per_pass: dict[bool, float] = {}

    @abstractmethod
    def _open_interval(self) -> PassInterval: ...

    def _is_inference_mode(self) -> bool:
        return bool(_DEFAULT_INFERENCE_PREDICATE())

    def deliver_reading(self, compute: Callable[[], float]) -> float:
        return compute()

    def start(self) -> LivePassStopwatch:
        return LivePassStopwatch(self, self._open_interval())

    @classmethod
    def accepts_calibration_window(cls, *, tokens: int, pass_units: float) -> bool:
        return int(tokens) >= cls.MIN_CALIBRATION_TOKENS and float(pass_units) >= cls.MIN_CALIBRATION_PASSES

    @classmethod
    def canonicalize_elapsed_ms(cls, elapsed_ms: float, *, pass_units: float, tokens: int) -> float:
        clean_ms = _validate_hardware_elapsed_ms(elapsed_ms)
        p_cur = max(1e-3, float(pass_units))
        canonical_tokens = float(cls.CANONICAL_SENSE_TOKENS)
        effective_tokens = max(canonical_tokens, float(max(0, int(tokens))))
        return max(MIN_POSITIVE_PASS_MS, (clean_ms / p_cur) * (canonical_tokens / effective_tokens))

    def _record_canonical_sample(self, is_inference: bool, canonical_one_pass_ms: float) -> None:
        sample = _validate_hardware_elapsed_ms(canonical_one_pass_ms)
        key = bool(is_inference)
        buf = self._recent_ms_per_pass.setdefault(key, deque(maxlen=self.MEDIAN_WINDOW))
        buf.append(sample)
        ordered = sorted(buf)
        n = len(ordered)
        filtered = ordered[0] if n <= 2 else ordered[n // 2]
        if n <= 3 or key not in self._ema_ms_per_pass:
            self._ema_ms_per_pass[key] = filtered
        else:
            self._ema_ms_per_pass[key] = (
                self.EMA_ALPHA * filtered + (1.0 - self.EMA_ALPHA) * self._ema_ms_per_pass[key]
            )

    def _retire_ready_samples(self) -> None:
        while self._pending and self._pending[0][3].is_ready():
            p_units, ev_tokens, is_inf, end = self._pending.popleft()
            if end.is_clean() and self.accepts_calibration_window(tokens=ev_tokens, pass_units=p_units):
                self._record_canonical_sample(
                    is_inf,
                    self.canonicalize_elapsed_ms(end.read_ms(), pass_units=p_units, tokens=ev_tokens),
                )

    def _active_rate(self) -> float:
        return self._ema_ms_per_pass[True] if True in self._ema_ms_per_pass else self._ema_ms_per_pass[False]

    def is_calibrated(self) -> bool:
        self._retire_ready_samples()
        return bool(self._ema_ms_per_pass)

    def record_and_measure(
        self,
        end: PassIntervalEnd,
        *,
        pass_units: int | float,
        tokens: int,
    ) -> float:
        self._retire_ready_samples()
        p_cur = max(1e-3, float(pass_units))
        clean_tokens = max(0, int(tokens))
        is_inf = self._is_inference_mode()
        eligible = self.accepts_calibration_window(tokens=clean_tokens, pass_units=p_cur)
        if not self._ema_ms_per_pass:
            raw_ms = end.read_ms()
            canonical_ms = self.canonicalize_elapsed_ms(raw_ms, pass_units=p_cur, tokens=clean_tokens)
            if eligible and end.is_clean():
                self._record_canonical_sample(is_inf, canonical_ms)
                return round(max(MIN_POSITIVE_PASS_MS, p_cur * self._active_rate()), 4)
            return round(max(MIN_POSITIVE_PASS_MS, p_cur * canonical_ms), 4)
        if eligible:
            if end.is_ready():
                if end.is_clean():
                    self._record_canonical_sample(
                        is_inf,
                        self.canonicalize_elapsed_ms(end.read_ms(), pass_units=p_cur, tokens=clean_tokens),
                    )
            else:
                self._pending.append((p_cur, clean_tokens, is_inf, end))
        return round(max(MIN_POSITIVE_PASS_MS, p_cur * self._active_rate()), 4)

    def estimate_pass_ms(
        self,
        *,
        pass_units: int | float,
        tokens: int = 0,
        interval: PassInterval | None = None,
    ) -> float:
        self._retire_ready_samples()
        p_cur = max(1e-3, float(pass_units))
        if self._ema_ms_per_pass:
            return round(max(MIN_POSITIVE_PASS_MS, p_cur * self._active_rate()), 4)
        if not isinstance(interval, PassInterval):
            raise RuntimeError(
                f"{type(self).__name__} has no calibrated hardware pass samples and no live PassInterval"
            )
        end = interval.capture_end()
        canonical_ms = self.canonicalize_elapsed_ms(end.read_ms(), pass_units=p_cur, tokens=tokens)
        return round(max(MIN_POSITIVE_PASS_MS, p_cur * canonical_ms), 4)

    @classmethod
    def stopwatch(cls) -> LivePassStopwatch:
        return _ACTIVE_PASS_CLOCK.start()

    @classmethod
    def active_clock(cls) -> PassClock:
        return _ACTIVE_PASS_CLOCK

    @classmethod
    def install(cls, clock: PassClock) -> None:
        global _ACTIVE_PASS_CLOCK
        _ACTIVE_PASS_CLOCK = clock

    @classmethod
    def set_synchronize(cls, synchronize: Callable[[], None]) -> None:
        global _DEFAULT_SYNCHRONIZE
        _DEFAULT_SYNCHRONIZE = synchronize

    @classmethod
    def set_inference_predicate(cls, predicate: Callable[[], bool]) -> None:
        global _DEFAULT_INFERENCE_PREDICATE
        _DEFAULT_INFERENCE_PREDICATE = predicate


class CpuPassClock(PassClock):
    """First-class calibrated CPU `PassClock` backend using `time.perf_counter_ns()`."""

    def __init__(self, synchronize: Callable[[], None] = _default_synchronize) -> None:
        super().__init__()
        self._synchronize = synchronize

    def _open_interval(self) -> PassInterval:
        return PassInterval(self._synchronize)


LivePassClock = CpuPassClock


class HeldPassClock(PassClock):
    """Backend-delegating replay clock: records the active backend's k-th reading on first activation
    and replays it deterministically on subsequent activations."""

    def __init__(self, synchronize: Callable[[], None] = _default_synchronize) -> None:
        super().__init__()
        self._delegates: list[PassClock] = [CpuPassClock(synchronize)]
        self._readings: list[float] = []
        self._cursor = 0

    def _delegate(self) -> PassClock:
        return self._delegates[-1]

    def _open_interval(self) -> PassInterval:
        return self._delegate()._open_interval()

    def is_calibrated(self) -> bool:
        return self._delegate().is_calibrated()

    def record_and_measure(self, end: PassIntervalEnd, *, pass_units: int | float, tokens: int) -> float:
        return self._delegate().record_and_measure(end, pass_units=pass_units, tokens=tokens)

    def estimate_pass_ms(
        self,
        *,
        pass_units: int | float,
        tokens: int = 0,
        interval: PassInterval | None = None,
    ) -> float:
        return self._delegate().estimate_pass_ms(pass_units=pass_units, tokens=tokens, interval=interval)

    def deliver_reading(self, compute: Callable[[], float]) -> float:
        return self.replay_or_record(compute)

    def start(self) -> LivePassStopwatch:
        inner = self._delegate().start()
        return LivePassStopwatch(self, inner._interval)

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
        if previous is not self:
            self._delegates.append(previous)
        _ACTIVE_PASS_CLOCK = self
        try:
            yield
        finally:
            _ACTIVE_PASS_CLOCK = previous
            if len(self._delegates) > 1:
                self._delegates.pop()


_ACTIVE_PASS_CLOCK: PassClock = CpuPassClock()


__all__ = (
    "CANONICAL_SENSE_TOKENS",
    "CpuPassClock",
    "HeldPassClock",
    "HeldPassStopwatch",
    "LivePassClock",
    "LivePassStopwatch",
    "MIN_POSITIVE_PASS_MS",
    "PassClock",
    "PassInterval",
    "PassIntervalEnd",
)
