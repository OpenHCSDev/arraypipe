"""The session state and core lifecycle primitives every Session capability shares."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path
from types import ModuleType
from typing import ClassVar

from arraypipe.config.pipeline_config import GlobalPipelineConfig
from arraypipe.debug.debug_artifacts import DebugSnapshot
from arraypipe.debug.debug_snapshot_stores import (
    DebugSession,
    DebugTerminalSummary,
)
from arraypipe.execution.manager_execution_state import ManagerExecutionState
from arraypipe.execution.orchestrator_states import OrchestratorState
from arraypipe.execution.session_events import (
    AvailabilityChanged,
    CompiledStateChanged,
    DatasetRunning,
    DatasetStateChanged,
    DatasetsChanged,
    ExecutionStateChanged,
    RuntimeProjectionChanged,
    SessionEvent,
    SessionEventLog,
    SessionEventRecord,
)
from arraypipe.progress.debug_projection import (
    DebugRuntimeProjection,
    RuntimeProjectionBundle,
)
from arraypipe.progress.execution_runtime_projection import ExecutionRuntimeProjection
from arraypipe.session.compilation import CompiledDataset
from arraypipe.session.execution_batch import ExecutionBatchRuntime
from arraypipe.session.execution_client import ZMQClientService
from arraypipe.session.live_measurements import LiveMeasurementTable
from arraypipe.session.session_policies import (
    DatasetAccess,
    FinishedExecution,
    MainThread,
    Renderer,
    SubmittedExecution,
)
from objectstate.object_state import ObjectStateRegistry


class SessionState:
    """Declares the state Session builds once and its capability mixins share."""

    example_pipeline: ClassVar[ModuleType]
    """Module whose source :meth:`load_example_pipeline` loads, declared by the application's session."""

    main_thread: MainThread
    dataset_access: DatasetAccess
    workspace_root: Path
    renderer: Renderer
    event_log: SessionEventLog
    global_config: GlobalPipelineConfig
    batch: ExecutionBatchRuntime
    client: ZMQClientService
    selected_scope_ids: tuple[str, ...]
    current_scope_id: str
    compiled: dict[str, CompiledDataset]
    init_pending: set[str]
    compile_pending: set[str]
    _execution_state: ManagerExecutionState
    _batch_number: int
    debug_sessions: dict[str, DebugSession]
    debug_snapshots: dict[str, tuple[DebugSnapshot, ...]]
    debug_terminal_summaries: dict[str, DebugTerminalSummary]
    inspected_debug_sessions: dict[str, DebugSession]
    runtime_projection: ExecutionRuntimeProjection
    debug_runtime_projection: DebugRuntimeProjection
    live_measurements: LiveMeasurementTable
    submitted_executions: dict[str, SubmittedExecution]
    finished_executions: dict[str, FinishedExecution]
    _debug_compile_artifacts: dict[str, str]

    # -- events ---------------------------------------------------------------

    def publish(self, event: SessionEvent) -> SessionEventRecord:
        return self.event_log.publish(event)

    def refresh(self) -> None:
        self.publish(DatasetsChanged())
        self.publish(AvailabilityChanged())

    # -- admission ------------------------------------------------------------

    def has_pending_definition_work(self, scope_id: str | None = None) -> bool:
        pending = self.init_pending | self.compile_pending
        return bool(pending) if scope_id is None else scope_id in pending

    def has_active_work(self, scope_id: str) -> bool:
        return self.batch[scope_id].is_active or self.has_pending_definition_work(
            scope_id
        )

    def require_definition_mutation_allowed(self, scope_id: str | None = None) -> None:
        if self.has_pending_definition_work(scope_id):
            raise RuntimeError(
                "Pipeline definitions cannot change while the affected dataset has "
                "active initialization or compilation. Other datasets remain editable."
            )

    def require_work_allowed(self, scope_id: str) -> None:
        if self.has_active_work(scope_id):
            raise RuntimeError(
                "The affected dataset has active initialization, compilation, or "
                "execution."
            )

    def require_execution_allowed(self, scope_ids: Iterable[str]) -> None:
        if self.execution_state.busy or self.batch.active_datasets:
            raise RuntimeError("An execution batch is already active.")
        for scope_id in scope_ids:
            self.require_definition_mutation_allowed(scope_id)

    # -- runtime state --------------------------------------------------------

    @property
    def execution_state(self) -> ManagerExecutionState:
        return self._execution_state

    @execution_state.setter
    def execution_state(self, state: ManagerExecutionState) -> None:
        if not isinstance(state, ManagerExecutionState):
            raise TypeError(
                f"execution_state must be ManagerExecutionState, got {state!r}."
            )
        if state is self._execution_state:
            return
        self._execution_state = state
        self.publish(ExecutionStateChanged(state))
        self.publish(AvailabilityChanged())

    def set_dataset_state(self, scope_id: str, state: type[OrchestratorState]) -> None:
        orchestrator = ObjectStateRegistry.get_object(scope_id)
        if orchestrator is not None:
            orchestrator._state = state
        self.publish(DatasetStateChanged(scope_id, state))
        self.publish(DatasetsChanged())

    def compiled_inspection(self, scope_id: str):
        """The compiler's artifact inspection of a compiled dataset, if any."""

        compiled = self.compiled.get(scope_id)
        return None if compiled is None else compiled.inspection

    def set_compiled(self, scope_id: str, compiled: CompiledDataset) -> None:
        self.compiled[scope_id] = compiled
        self.publish(CompiledStateChanged(scope_id, compiled))
        self.publish(AvailabilityChanged())

    def clear_compiled(self, scope_id: str) -> None:
        self.compiled.pop(scope_id, None)
        self.publish(CompiledStateChanged(scope_id, None))
        self.publish(AvailabilityChanged())

    def mark_compile_pending(self, scope_ids: Iterable[str]) -> None:
        self.compile_pending.update(scope_ids)
        self.refresh()

    def clear_compile_pending(self, scope_ids: Iterable[str]) -> None:
        self.compile_pending.difference_update(scope_ids)
        self.refresh()

    def install_runtime_projection(self, bundle: RuntimeProjectionBundle) -> None:
        self.runtime_projection = bundle.execution
        self.debug_runtime_projection = bundle.debug
        self.publish(RuntimeProjectionChanged(bundle.execution))
        self.publish(DatasetsChanged())

    def dataset_running(self, scope_id: str) -> None:
        self.publish(DatasetRunning(scope_id))
        self.publish(DatasetsChanged())

    def summarize_finished_batch(self, completed_count: int) -> str:
        """Write any cross-dataset summary of a finished batch; returns its status-line suffix.

        The kernel writes none; an application's session subclass adds its own.
        """

        return ""
