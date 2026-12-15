"""Typed debug/test-mode substrate for ArrayPipe runtime execution."""

from __future__ import annotations

import threading
import time
import traceback
from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from typing import Any, ClassVar, TypeVar

from metaclass_registry import AutoRegisterMeta
from python_introspect import dataclass_from_mapping, project_dataclass, to_jsonable

from arraypipe.artifacts.plans import ArtifactSpecRef
from arraypipe.debug.debug_artifacts import (
    DebugArtifactRef,
    DebugArtifactRefProjection,
    DebugBoundaryState,
    DebugExecutionContextBase,
    DebugSnapshot,
)
from arraypipe.util.debug_protocols import DebugValueProjector
from arraypipe.debug.debug_types import (
    DebugCursor,
    DebugInvocationParameter,
    DebugSessionCursorFields,
    DebugSessionExecutionFieldsMixin,
    DebugWorkerState,
    PausedDebugWorker,
    RunningDebugWorker,
    StoppedDebugWorker,
)
from arraypipe.progress.types import (
    ErrorProgressStatus,
    StartedProgressStatus,
    SuccessProgressStatus,
)
from arraypipe.registry import KeyedAutoRegistry


_T = TypeVar("_T")


class DebugCommandType(KeyedAutoRegistry, registry_key="name"):
    """One user-facing debug/test-mode command; each command is a subclass.

    ``name`` is the command's wire spelling. A command owns what it does to a
    paused persistent worker.
    """

    name: ClassVar[str | None] = None

    @classmethod
    def apply_to_worker(cls, controller: DebugPausedWorkerController) -> None:
        """Leave the worker paused at its current boundary."""

        controller.pause()

    @classmethod
    def handle_replay_cursor(cls, displayed, scope_id, owner) -> DebugCursor | None:
        """Dispatch behavior for _replay_cursor."""
        del displayed, scope_id, owner
        return None

    @classmethod
    def handle_run_debug(cls, scope_id: str, owner) -> None:
        """Dispatch behavior for run_debug."""
        pass


class AdvancesOneDebugBoundary:
    """Trait for debug commands that release exactly one boundary."""

    @classmethod
    def apply_to_worker(cls, controller: DebugPausedWorkerController) -> None:
        controller.release_one_boundary()


class ToggleDebugCommand(DebugCommandType):
    name = "toggle"


class StepDebugCommand(AdvancesOneDebugBoundary, DebugCommandType):
    name = "step"

    @classmethod
    def handle_replay_cursor(cls, displayed, scope_id, owner) -> DebugCursor | None:
        if displayed is not None and displayed.has_cursor():
            return displayed.cursor
        summary = owner.editor.session.debug_terminal_summaries.get(scope_id)
        if summary is not None:
            return summary.cursor
        return None


class RunDebugCommand(DebugCommandType):
    name = "run"

    @classmethod
    def apply_to_worker(cls, controller: DebugPausedWorkerController) -> None:
        controller.run_continuously()


class RunToPauseDebugCommand(AdvancesOneDebugBoundary, DebugCommandType):
    name = "run_to_pause"


class RestartDebugCommand(AdvancesOneDebugBoundary, DebugCommandType):
    name = "restart"

    @classmethod
    def handle_replay_cursor(cls, displayed, scope_id, owner) -> DebugCursor | None:
        if displayed is not None and displayed.has_dirty_from_cursor():
            return displayed.dirty_from_cursor
        return super().handle_replay_cursor(displayed, scope_id, owner)


class ChooseSourceGroupDebugCommand(DebugCommandType):
    name = "choose_source_group"


class RandomSourceGroupDebugCommand(DebugCommandType):
    name = "random_source_group"


class StopDebugCommand(DebugCommandType):
    name = "stop"

    @classmethod
    def apply_to_worker(cls, controller: DebugPausedWorkerController) -> None:
        controller.stop()

    @classmethod
    def handle_run_debug(cls, scope_id: str, owner) -> None:
        owner.debug_sessions.pop(scope_id, None)


class DebugBoundary(KeyedAutoRegistry, registry_key="name"):
    """Which runtime boundary a debug event reports; each boundary is a subclass.

    ``name`` is the boundary's wire spelling.
    """

    name: ClassVar[str | None] = None
    progress_status: ClassVar[type[ProgressStatus]]

    @classmethod
    def reported_output_refs(
        cls,
        output_artifacts: DebugArtifactRefProjection,
    ) -> tuple[DebugArtifactRef, ...]:
        return ()

    @classmethod
    def event_artifact_projection(
        cls,
        output_artifacts: DebugArtifactRefProjection,
        input_artifacts: DebugArtifactRefProjection,
    ) -> DebugArtifactRefProjection:
        return input_artifacts

    @classmethod
    def require_invocation_boundary(cls) -> None:
        """Allow non-exception invocation boundaries; ExceptionDebugBoundary overrides."""

    @classmethod
    def handle_should_stop_after_invocation(
        cls, owner: StepDebugInvocationExecutionStrategy
    ) -> bool:
        """Dispatch behavior for should_stop_after_invocation."""
        return False

    @classmethod
    def handle_wait_at_boundary(
        cls, owner: DebugPausedWorkerController, event: DebugEvent
    ) -> None:
        """Dispatch behavior for wait_at_boundary."""
        pass


class ReportsOutputArtifactsDebugBoundary(DebugBoundary):
    """Trait for boundaries that report the artifacts the invocation produced."""

    @classmethod
    def reported_output_refs(
        cls,
        output_artifacts: DebugArtifactRefProjection,
    ) -> tuple[DebugArtifactRef, ...]:
        return output_artifacts.refs

    @classmethod
    def event_artifact_projection(
        cls,
        output_artifacts: DebugArtifactRefProjection,
        input_artifacts: DebugArtifactRefProjection,
    ) -> DebugArtifactRefProjection:
        return output_artifacts


class BeforeInvocationDebugBoundary(DebugBoundary):
    name = "before_invocation"
    progress_status = StartedProgressStatus


class AfterInvocationDebugBoundary(ReportsOutputArtifactsDebugBoundary):
    name = "after_invocation"
    progress_status = SuccessProgressStatus

    @classmethod
    def handle_should_stop_after_invocation(
        cls, owner: StepDebugInvocationExecutionStrategy
    ) -> bool:
        owner._executed_invocations += 1
        return owner._executed_invocations >= 1

    @classmethod
    def handle_wait_at_boundary(
        cls, owner: DebugPausedWorkerController, event: DebugEvent
    ) -> None:
        with owner._condition:
            owner._cursor = event.cursor
            if owner._continuous:
                owner._state = RunningDebugWorker
                return
            if owner._step_permits > 0:
                owner._step_permits -= 1
                owner._state = RunningDebugWorker
                return
            owner._state = PausedDebugWorker
            while owner._state.waits_at_boundary:
                owner._condition.wait()
            if owner._state is StoppedDebugWorker:
                raise RuntimeError("Persistent debug worker was stopped.")


class ExceptionDebugBoundary(ReportsOutputArtifactsDebugBoundary):
    name = "exception"
    progress_status = ErrorProgressStatus

    @classmethod
    def require_invocation_boundary(cls) -> None:
        raise ValueError(f"{cls.name!r} debug events require an exception.")


@dataclass(frozen=True)
class DebugPausedWorkerStatus(DebugSessionCursorFields):
    """Status of a paused persistent debug worker."""

    state: type[DebugWorkerState]

    @classmethod
    def from_controller(
        cls,
        controller: DebugPausedWorkerController,
    ) -> DebugPausedWorkerStatus:
        return cls(
            debug_session_id=controller.debug_session_id,
            state=controller._state,
            cursor=controller._cursor,
        )


class DebugReplayMode(KeyedAutoRegistry, registry_key="name"):
    """How a debug replay reuses prepared execution state; each mode is a subclass."""

    name: ClassVar[str | None] = None
    retains_compile_artifact: ClassVar[bool] = True

    @classmethod
    def pause_controller_for(
        cls, debug_session_id: str
    ) -> DebugPausedWorkerController | None:
        return None

    @classmethod
    def cleanup_paused_worker(cls, debug_session_id: str) -> None:
        pass

    @classmethod
    def adjusted_worker_count(cls, configured: int) -> int:
        return configured

    @classmethod
    def adjusted_runtime_environment(
        cls,
        runtime_environment: CompiledRuntimeEnvironmentPlan,
    ) -> CompiledRuntimeEnvironmentPlan:
        return runtime_environment


class ColdReplay(DebugReplayMode):
    name = "cold"
    retains_compile_artifact = False


class WarmArtifactReplay(DebugReplayMode):
    name = "warm_artifact"


class PersistentPausedWorkerReplay(DebugReplayMode):
    name = "persistent_paused_worker"

    @classmethod
    def pause_controller_for(
        cls, debug_session_id: str
    ) -> DebugPausedWorkerController | None:
        return DebugPausedWorkerRegistry.controller_for(debug_session_id)

    @classmethod
    def adjusted_worker_count(cls, configured: int) -> int:
        return 1

    @classmethod
    def cleanup_paused_worker(cls, debug_session_id: str) -> None:
        DebugPausedWorkerRegistry.remove(debug_session_id)

    @classmethod
    def adjusted_runtime_environment(
        cls,
        runtime_environment: CompiledRuntimeEnvironmentPlan,
    ) -> CompiledRuntimeEnvironmentPlan:
        return runtime_environment.with_execution_shape(
            use_threading=True,
            configured_num_workers=1,
        )


@dataclass(frozen=True)
class DebugCommand:
    """Typed GUI command for a debug/test-mode session."""

    command_type: type[DebugCommandType]
    debug_session_id: str | None = None


@dataclass(frozen=True)
class DebugEvent(DebugBoundaryState):
    """Lightweight debug event emitted from runtime boundaries."""

    boundary_kind: ClassVar[str] = "event"

    event_type: type[DebugBoundary]
    traceback_text: str | None = None
    timestamp: float = field(default_factory=time.time)

    @classmethod
    def for_invocation(
        cls,
        *,
        event_type: type[DebugBoundary],
        cursor: DebugCursor,
        step_name: str,
        callable_name: str | None,
        axis_id: str | None,
        input_artifacts: DebugArtifactRefProjection,
        output_artifacts: DebugArtifactRefProjection = DebugArtifactRefProjection(),
        timing_seconds: float | None = None,
        invocation_parameters: tuple[DebugInvocationParameter, ...] = (),
    ) -> DebugEvent:
        event_type.require_invocation_boundary()
        reported_output_artifacts = event_type.reported_output_refs(output_artifacts)
        event_ref_projection = event_type.event_artifact_projection(
            output_artifacts,
            input_artifacts,
        )
        return cls(
            event_type=event_type,
            cursor=cursor,
            step_name=step_name,
            callable_name=callable_name,
            axis_id=axis_id,
            input_artifact_refs=input_artifacts.refs,
            output_artifact_refs=reported_output_artifacts,
            measurement_refs=event_ref_projection.measurement_refs,
            relationship_refs=event_ref_projection.relationship_refs,
            timing_seconds=timing_seconds,
            exception=None,
            traceback_text=None,
            invocation_parameters=invocation_parameters,
        )

    @classmethod
    def for_exception(
        cls,
        *,
        cursor: DebugCursor,
        step_name: str,
        callable_name: str | None,
        axis_id: str | None,
        input_artifacts: DebugArtifactRefProjection,
        output_artifacts: DebugArtifactRefProjection = DebugArtifactRefProjection(),
        exception: BaseException,
        timing_seconds: float | None = None,
        invocation_parameters: tuple[DebugInvocationParameter, ...] = (),
    ) -> DebugEvent:
        event_type = ExceptionDebugBoundary
        reported_output_artifacts = event_type.reported_output_refs(output_artifacts)
        event_ref_projection = event_type.event_artifact_projection(
            output_artifacts,
            input_artifacts,
        )
        return cls(
            event_type=event_type,
            cursor=cursor,
            step_name=step_name,
            callable_name=callable_name,
            axis_id=axis_id,
            input_artifact_refs=input_artifacts.refs,
            output_artifact_refs=reported_output_artifacts,
            measurement_refs=event_ref_projection.measurement_refs,
            relationship_refs=event_ref_projection.relationship_refs,
            timing_seconds=timing_seconds,
            exception=f"{type(exception).__name__}: {exception}",
            traceback_text=traceback.format_exc(),
            invocation_parameters=invocation_parameters,
        )

    def to_snapshot(self, *, snapshot_id: str) -> DebugSnapshot:
        """Build a metadata-only snapshot for this runtime event."""

        return project_dataclass(DebugSnapshot, self, snapshot_id=snapshot_id)


class DebugPausedWorkerController:
    """Thread-shared pause/resume controller for persistent debug replay."""

    def __init__(self, *, debug_session_id: str) -> None:
        if not debug_session_id:
            raise ValueError("debug_session_id cannot be empty.")
        self.debug_session_id = debug_session_id
        self._condition = threading.Condition()
        self._state = RunningDebugWorker
        self._cursor: DebugCursor | None = None
        self._context: DebugExecutionContext | None = None
        self._step_permits = 0
        self._continuous = False

    @property
    def status(self) -> DebugPausedWorkerStatus:
        with self._condition:
            return DebugPausedWorkerStatus.from_controller(self)

    def bind_context(self, context: DebugExecutionContext) -> None:
        with self._condition:
            self._context = context

    def runtime_inspection_context(self) -> tuple[object, str]:
        """Return (runtime_value_store, debug_session_id_prefix) for view construction."""
        with self._condition:
            if self._context is None:
                raise RuntimeError("Debug worker context is not available.")
            if self._state is not PausedDebugWorker:
                raise RuntimeError("Runtime inspection requires a paused debug worker.")
            return self._context.runtime_value_store, self.debug_session_id[:8]

    def apply_command(
        self, command_type: type[DebugCommandType]
    ) -> DebugPausedWorkerStatus:
        with self._condition:
            command_type.apply_to_worker(self)
            return DebugPausedWorkerStatus.from_controller(self)

    def pause(self) -> None:
        self._state = PausedDebugWorker

    def stop(self) -> None:
        self._state = StoppedDebugWorker
        self._condition.notify_all()

    def run_continuously(self) -> None:
        self._continuous = True
        self._state = RunningDebugWorker
        self._condition.notify_all()

    def release_one_boundary(self) -> None:
        self._continuous = False
        self._step_permits += 1
        self._state = RunningDebugWorker
        self._condition.notify_all()

    def wait_at_boundary(self, event: DebugEvent) -> None:
        event.event_type.handle_wait_at_boundary(self, event)


class DebugPausedWorkerRegistry:
    """Process-local registry for persistent debug worker controllers."""

    _controllers: ClassVar[dict[str, DebugPausedWorkerController]] = {}
    _lock: ClassVar[threading.Lock] = threading.Lock()

    @classmethod
    def controller_for(cls, debug_session_id: str) -> DebugPausedWorkerController:
        with cls._lock:
            controller = cls._controllers.get(debug_session_id)
            if controller is None:
                controller = DebugPausedWorkerController(
                    debug_session_id=debug_session_id
                )
                cls._controllers[debug_session_id] = controller
            return controller

    @classmethod
    def remove(cls, debug_session_id: str) -> None:
        with cls._lock:
            cls._controllers.pop(debug_session_id, None)


@dataclass(frozen=True, kw_only=True)
class DebugExecutionConfig(DebugSessionExecutionFieldsMixin):
    """Serializable debug execution settings carried by existing run requests."""

    CONFIG_PARAMS_KEY: ClassVar[str] = "debug_execution"

    command_type: type[DebugCommandType] = RunDebugCommand
    pause_step_indices: tuple[int, ...] = ()
    start_step_index: int = 0
    start_after_invocation_key: str | None = None
    replay_mode: type[DebugReplayMode] = ColdReplay

    def __post_init__(self) -> None:
        if not self.debug_session_id:
            raise ValueError("DebugExecutionConfig.debug_session_id cannot be empty.")
        if self.start_step_index < 0:
            raise ValueError("start_step_index cannot be negative.")

    def to_config_params(self) -> dict[str, Any]:
        return {self.CONFIG_PARAMS_KEY: to_jsonable(self)}

    def compile_cache_config_params(self) -> dict[str, Any]:
        """Return debug config params containing only compile-relevant state."""

        return replace(
            self,
            command_type=RunDebugCommand,
            start_step_index=0,
            start_after_invocation_key=None,
        ).to_config_params()

    @classmethod
    def compatibility_config_params(
        cls,
        config_params: Mapping[str, Any] | None,
    ) -> dict[str, Any] | None:
        """Normalize debug replay config for compile-artifact compatibility checks."""

        if not config_params:
            return None
        payload = config_params.get(cls.CONFIG_PARAMS_KEY)
        if payload is None:
            return dict(config_params)
        normalized = dict(config_params)
        normalized.update(cls.from_payload(payload).compile_cache_config_params())
        return normalized

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> DebugExecutionConfig:
        return dataclass_from_mapping(cls, payload)


class SkipIfNoKeyShouldSkipInvocationMixin:
    """Shared __skip_if_no_key__, should_skip_invocation, should_stop_after_invocation declarations."""

    __skip_if_no_key__ = True

    def should_skip_invocation(self, cursor: DebugCursor) -> bool:
        del cursor
        return False

    def should_stop_after_invocation(self, event: DebugEvent) -> bool:
        del event
        return False


class DebugCommandStrategy(ABC, metaclass=AutoRegisterMeta):
    """Shared command-keyed strategy registry and config binding for debug runs."""

    __registry_key__ = "command_type"
    __skip_if_no_key__ = True

    command_type: ClassVar[type[DebugCommandType] | None] = None

    def __init__(self, config: DebugExecutionConfig | None = None) -> None:
        self.config = config


class DebugInvocationExecutionStrategy(
    SkipIfNoKeyShouldSkipInvocationMixin,
    DebugCommandStrategy,
):
    """Command-specific invocation execution window for bounded debug runs."""

    __registry__: ClassVar[
        dict[type[DebugCommandType], type[DebugInvocationExecutionStrategy]]
    ] = {}

    @classmethod
    def for_config(
        cls,
        config: DebugExecutionConfig,
    ) -> DebugInvocationExecutionStrategy:
        strategy_type = cls.__registry__.get(
            config.command_type,
            NeverStopDebugInvocationExecutionStrategy,
        )
        return strategy_type(config)


class NeverStopDebugInvocationExecutionStrategy(DebugInvocationExecutionStrategy):
    """Default invocation strategy for commands that stop at step boundaries."""


class StepDebugInvocationExecutionStrategy(DebugInvocationExecutionStrategy):
    """Execute exactly one compiled invocation for the debug STEP command."""

    command_type = StepDebugCommand

    def __init__(self, config: DebugExecutionConfig | None = None) -> None:
        super().__init__(config)
        self._executed_invocations = 0
        self._waiting_for_start_after = bool(
            config and config.start_after_invocation_key
        )

    def should_skip_invocation(self, cursor: DebugCursor) -> bool:
        if self.config is None or not self._waiting_for_start_after:
            return False
        if cursor.invocation_key == self.config.start_after_invocation_key:
            self._waiting_for_start_after = False
        return True

    def should_stop_after_invocation(self, event: DebugEvent) -> bool:
        return event.event_type.handle_should_stop_after_invocation(self)


class DebugExecutionContext(DebugExecutionContextBase):
    """Execution context owned by a running pipeline worker."""

    debug_event_sink: DebugEventSink
    runtime_value_store: RuntimeValueStore

    @abstractmethod
    def install_debug_event_sink(self, debug_event_sink: DebugEventSink) -> None:
        """Install the debug sink selected for this execution context."""


class DebugEventSink(SkipIfNoKeyShouldSkipInvocationMixin, metaclass=AutoRegisterMeta):
    """Runtime sink for debug/test-mode events."""

    __registry_key__ = "sink_kind"
    __registry__: ClassVar[dict[str, type[DebugEventSink]]] = {}

    sink_kind: ClassVar[str | None] = None

    @classmethod
    def registered_types(cls) -> tuple[type[DebugEventSink], ...]:
        return tuple(cls.__registry__.values())

    def record(self, event: DebugEvent) -> None:
        """Record one debug event."""

    def record_before_invocation(
        self,
        executor: object,
        main_data_arg: object,
        final_kwargs: Mapping[str, object],
        *,
        loaded_artifact_payloads: Mapping[ArtifactSpecRef, object],
        plane_projector: DebugValueProjector | None,
    ) -> None:
        """Record a before-invocation boundary event when this sink captures events."""
        primary_parameter = executor.invocation.primary_input_parameter_name
        if primary_parameter is None:
            raise TypeError(
                f"Callable {executor.invocation.contract.function_name!r} has no declared primary input "
                "parameter for runtime invocation diagnostics."
            )
        bound_parameters = dict(final_kwargs)
        bound_parameters[primary_parameter] = main_data_arg
        self.record(
            executor.debug_event(
                BeforeInvocationDebugBoundary,
                invocation_parameters=DebugInvocationParameter.from_kwargs(
                    bound_parameters,
                    plane_projector=plane_projector,
                ),
                input_artifact_values=loaded_artifact_payloads,
            )
        )

    def record_exception(self, executor: object, exception: Exception) -> None:
        """Record an invocation exception when this sink captures events."""
        self.record(executor.debug_exception_event(exception))

    def record_after_invocation(
        self,
        executor: object,
        timing_seconds: float,
    ) -> bool:
        """Record an after-invocation event and return whether execution should stop."""
        after_event = executor.debug_event(
            AfterInvocationDebugBoundary,
            timing_seconds=timing_seconds,
        )
        self.record(after_event)
        return self.should_stop_after_invocation(after_event)
