"""Nominal, deterministically pre-validated training-loop and callback algebra.

Replaces hand-written per-stage ``for step ... while True: try ... except OOM`` loops
with one shared, nominal lifecycle owner inside ``personal-model`` (zero external
framework dependency, zero ``**kwargs`` magic, zero string/bool control-flow dispatch):

- :class:`TrainingControlFlow`: closed nominal exception family carrying typed
  step-level control transitions (:class:`RetryStepControl`,
  :class:`SkipStepUpdateControl`, :class:`StopTrainingControl`).
- :class:`TrainingCallback`: ordered nominal lifecycle hooks with compile-time
  legality declarations (``order``, ``allows_duplicates``, ``requires_callbacks``,
  ``conflicts_with``) checked deterministically by
  :meth:`TrainingCallback.validate_composition` before spending GPU time.
- Reusable orthogonal callbacks owning the cross-stage training mechanics:
  :class:`TelemetryEmitCallback`, :class:`PostStepHookCallback`.
- :class:`TrainingLoop`: immutable runner that validates and orders its callbacks at
  construction and drives the step/attempt lifecycle cleanly across any stage trainer.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from contextlib import AbstractContextManager, ExitStack, nullcontext
from dataclasses import dataclass, field
from abc import ABC, abstractmethod
from typing import Generic, TypeVar, cast, ClassVar


def _never_stop() -> bool:
    return False


class TrainingLoopCompositionError(ValueError):
    """Deterministic pre-run error raised when callback composition violates declared rules."""


class TrainingControlFlow(Exception):
    """Base class for nominal control-flow transitions inside :class:`TrainingLoop`."""


class RetryStepControl(TrainingControlFlow):
    """Abort the current attempt cleanly and retry the same optimizer step."""


class SkipStepControl(TrainingControlFlow):
    """Skip the entire current step (attempt finalization, post-step hooks, and record append)."""


class SkipStepUpdateControl(TrainingControlFlow):
    """Skip finalizing the current step attempt and proceed to post-step hooks."""


class StopTrainingControl(TrainingControlFlow):
    """Terminate the training loop cleanly after finishing the current step."""

    def __init__(self, reason: str = "stop_requested") -> None:
        self.reason = reason
        super().__init__(reason)


class AttemptFailurePolicy(ABC):
    """Nominal policy identifying recoverable attempt failures (e.g. device OOM)."""

    catchable: ClassVar[tuple[type[BaseException], ...]] = ()

    @abstractmethod
    def recognizes(self, failure: BaseException) -> bool:
        """Return whether ``failure`` is handled by this policy."""


class NoAttemptFailurePolicy(AttemptFailurePolicy):
    """Default policy when no recoverable attempt failures are declared."""

    def recognizes(self, failure: BaseException) -> bool:
        del failure
        return False


@dataclass
class TrainingLoopState:
    """Mutable per-run and per-step state shared explicitly across loop callbacks."""

    step: int = 0
    attempt: int = 0
    record: dict[str, object] = field(default_factory=dict)
    records: list[dict[str, object]] = field(default_factory=list)

    def reset_for_step(self, step: int) -> None:
        self.step = step
        self.attempt = 0
        self.record = {}

    def reset_for_attempt(self, attempt: int) -> None:
        self.attempt = attempt
        self.record = {}


StateT = TypeVar('StateT', bound=TrainingLoopState)


class TrainingCallback(ABC, Generic[StateT]):
    """Ordered nominal lifecycle callback with deterministic pre-run legality checks."""

    order: ClassVar[int] = 0
    allows_duplicates: ClassVar[bool] = False
    requires_callbacks: ClassVar[tuple[type[TrainingCallback], ...]] = ()
    conflicts_with: ClassVar[tuple[type[TrainingCallback], ...]] = ()

    def before_fit(self, state: StateT) -> None:
        del state

    def before_step(self, state: StateT) -> None:
        del state

    def before_attempt(self, state: StateT) -> None:
        del state

    def attempt_context(
        self,
        state: StateT,
    ) -> AbstractContextManager[None]:
        del state
        return nullcontext()

    def on_allocation_failure(
        self,
        state: StateT,
        failure: BaseException,
    ) -> None:
        """React to a recognized :class:`DeviceAllocationFailure`.

        A callback that recovers from the failure (for example by halving
        micro-batch rows in a hardware envelope) raises :class:`RetryStepControl`.
        """
        del state, failure

    def after_attempt(self, state: StateT) -> None:
        del state

    def after_step(self, state: StateT) -> None:
        del state

    def after_fit(self, state: StateT) -> None:
        del state

    @classmethod
    def validate_composition(
        cls,
        callbacks: Sequence[TrainingCallback[StateT]],
    ) -> tuple[TrainingCallback, ...]:
        """Validate callback legality deterministically and return canonical execution order."""
        seen_singletons: set[type[TrainingCallback]] = set()
        present_types: list[type[TrainingCallback]] = []
        for callback in callbacks:
            if not isinstance(callback, TrainingCallback):
                raise TrainingLoopCompositionError(
                    f"Expected TrainingCallback instance, got {type(callback).__name__}."
                )
            cb_type = type(callback)
            if not cb_type.allows_duplicates:
                if cb_type in seen_singletons:
                    raise TrainingLoopCompositionError(
                        f"Duplicate callback {cb_type.__name__} is not allowed in one TrainingLoop."
                    )
                seen_singletons.add(cb_type)
            present_types.append(cb_type)

        for cb_type in present_types:
            for required in cb_type.requires_callbacks:
                if not any(issubclass(present, required) for present in present_types):
                    raise TrainingLoopCompositionError(
                        f"Callback {cb_type.__name__} requires {required.__name__} in the same TrainingLoop."
                    )
            for forbidden in cb_type.conflicts_with:
                if any(
                    present is not cb_type and issubclass(present, forbidden)
                    for present in present_types
                ):
                    raise TrainingLoopCompositionError(
                        f"Callback {cb_type.__name__} conflicts with {forbidden.__name__} in the same TrainingLoop."
                    )

        indexed = list(enumerate(callbacks))
        indexed.sort(key=lambda item: (type(item[1]).order, item[0]))
        return tuple(callback for _, callback in indexed)


@dataclass(frozen=True)
class TelemetryEmitCallback(TrainingCallback[StateT]):
    """Emits each completed step's telemetry record after attempt finalization."""

    order: ClassVar[int] = 80

    emit: Callable[[dict[str, object]], None]

    def after_step(self, state: StateT) -> None:
        if state.record:
            state.record.setdefault("attempt", state.attempt)
            self.emit(state.record)


@dataclass(frozen=True)
class PostStepHookCallback(TrainingCallback[StateT]):
    """Runs a post-step hook (optionally inside a scope) and checks stop predicates."""

    order: ClassVar[int] = 90

    after: Callable[[int], None]
    stop_requested: Callable[[], bool] = _never_stop
    scope_factory: Callable[[], AbstractContextManager[None]] = nullcontext

    def after_step(self, state: StateT) -> None:
        with self.scope_factory():
            self.after(state.step)
        if self.stop_requested():
            raise StopTrainingControl("stop_requested")


@dataclass(frozen=True)
class TrainingLoop(Generic[StateT]):
    """Deterministic, nominal training loop composing ordered :class:`TrainingCallback`s."""

    callbacks: tuple[TrainingCallback[StateT], ...] = ()
    failure_policy: AttemptFailurePolicy = field(default_factory=NoAttemptFailurePolicy)
    state_factory: Callable[[], StateT] = cast(Callable[[], StateT], TrainingLoopState)

    def __post_init__(self) -> None:
        validated = TrainingCallback.validate_composition(self.callbacks)
        object.__setattr__(self, "callbacks", validated)

    def run(
        self,
        steps: Iterable[int],
        *,
        execute_attempt: Callable[[StateT], None],
    ) -> list[dict[str, object]]:
        return self._run_with_state(
            steps,
            state=self.state_factory(),
            execute_attempt=execute_attempt,
        )

    def _run_with_state(
        self,
        steps: Iterable[int],
        *,
        state: StateT,
        execute_attempt: Callable[[StateT], None],
    ) -> list[dict[str, object]]:
        for callback in self.callbacks:
            callback.before_fit(state)
        try:
            for step in steps:
                state.reset_for_step(step)
                try:
                    for callback in self.callbacks:
                        callback.before_step(state)
                    attempt = 0
                    while True:
                        state.reset_for_attempt(attempt)
                        for callback in self.callbacks:
                            callback.before_attempt(state)
                        try:
                            with ExitStack() as stack:
                                for callback in self.callbacks:
                                    stack.enter_context(callback.attempt_context(state))
                                execute_attempt(state)
                        except RetryStepControl:
                            attempt += 1
                            continue
                        except SkipStepUpdateControl:
                            break
                        except self.failure_policy.catchable as failure:
                            if not self.failure_policy.recognizes(failure):
                                raise
                            try:
                                for callback in self.callbacks:
                                    callback.on_allocation_failure(state, failure)
                            except RetryStepControl:
                                attempt += 1
                                continue
                            raise
                        for callback in self.callbacks:
                            callback.after_attempt(state)
                        break
                    for callback in self.callbacks:
                        callback.after_step(state)
                except SkipStepControl:
                    continue
                except StopTrainingControl:
                    if state.record:
                        state.records.append(state.record)
                    break
                if state.record:
                    state.records.append(state.record)
        finally:
            for callback in self.callbacks:
                callback.after_fit(state)
        return state.records


__all__ = [
    "AttemptFailurePolicy",
    "NoAttemptFailurePolicy",
    "PostStepHookCallback",
    "RetryStepControl",
    "SkipStepControl",
    "SkipStepUpdateControl",
    "StopTrainingControl",
    "TelemetryEmitCallback",
    "TrainingCallback",
    "TrainingControlFlow",
    "TrainingLoop",
    "TrainingLoopCompositionError",
    "TrainingLoopState",
]
