"""The session: every client's datasets, pipelines and executions.

Durable authoring state (the dataset list, each dataset's PipelineConfig and
pipeline steps) lives in ObjectState. Runtime state (pending work, compiled
artifacts, the execution batch, debug sessions, the runtime projection) lives
here and is reset with the session. Clients run operations against it and
follow :attr:`Session.event_log` (``after`` or ``subscribe``); none of them
keeps a copy.
"""
from __future__ import annotations

import inspect
import logging
from collections.abc import Callable
from pathlib import Path

from arraypipe.application import Application
from arraypipe.config.pipeline_config import GlobalPipelineConfig, PipelineConfig
from arraypipe.config.zmq_config import CheckoutZMQConfig
from arraypipe.debug.debug_artifacts import DebugSnapshot
from arraypipe.debug.debug_snapshot_stores import (
    DebugSession,
    DebugTerminalSummary,
)
from arraypipe.execution.manager_execution_state import ManagerExecutionState
from arraypipe.execution.session_events import (
    AvailabilityChanged,
    DatasetConfigChanged,
    ErrorReported,
    GlobalConfigChanged,
    ServerCompatibilityObserved,
    ServerConnectionChanged,
    SessionEventLog,
    StatusReported,
)
from arraypipe.io.pipeline_document import PipelineDocument, PipelineDocumentCodec
from arraypipe.io.pipeline_import import PipelineImporter
from arraypipe.progress.debug_projection import DebugRuntimeProjection
from arraypipe.progress.execution_runtime_projection import ExecutionRuntimeProjection
from arraypipe.progress.registry import registry
from arraypipe.session.compilation import CompiledDataset
from arraypipe.session.datasets import dataset_list_state, dataset_scope_ids
from arraypipe.session.execution_batch import ExecutionBatchRuntime
from arraypipe.session.execution_client import ZMQClientService
from arraypipe.session.live_measurements import LiveMeasurementTable
from arraypipe.session.pipelines import PipelineObjectStateBinding
from arraypipe.session.session_policies import (
    DatasetAccess,
    FinishedExecution,
    MainThread,
    NoRenderer,
    Renderer,
    SubmittedExecution,
    UnrestrictedDatasetAccess,
)
from formbridge.services.async_operation_executor import AsyncOperationExecutor
from formbridge.services.zmq_server_scan_service import EndpointObservationSnapshot
from objectstate import set_global_config
from objectstate.object_state import ObjectStateRegistry
from zmqruntime.startup import EndpointStartupPhase, EndpointStartupStatus
from arraypipe.dataset_sources.dataset_scopes import DatasetScope
from arraypipe.debug.debug_runtime import DebugCommandType
from arraypipe.debug.debug_session_projection import DebugPauseBoundaryState
from arraypipe.session.debug_runs import DebugRunRequest
from arraypipe.debug.debug_session_projection import DebugSessionProjectionContext
from arraypipe.debug.debug_session_projection import DebugSessionTargetState
from arraypipe.execution.session_events import DebugSnapshotAvailable
from arraypipe.session.progress_notifications import DebugSnapshotAvailableNotification
from arraypipe.debug.debug_runtime import PersistentPausedWorkerReplay
from arraypipe.session.pipeline_scope import PipelineScopeIdentity
from arraypipe.debug.debug_runtime import RunDebugCommand
from arraypipe.session.run_requests import dataset_pipeline_request
from arraypipe.execution.session_events import BatchFinished
from zmqruntime.execution import BatchSubmitWaitEngine
from zmqruntime.execution import CallbackBatchSubmitWaitPolicy
from typing import ClassVar
from arraypipe.execution.session_events import CompilationFailed
from arraypipe.execution.session_events import DatasetExecutionFinished
from arraypipe.session.compilation import DatasetPipelineRequest
from arraypipe.dataset_sources.dataset_roots import DatasetRootRule
from arraypipe.execution.session_events import DatasetsChanged
from arraypipe.debug.debug_types import DebugArtifactExportResponse
from arraypipe.debug.debug_artifacts import DebugArtifactRef
from arraypipe.session.debug_runs import DebugClientResultT
from arraypipe.debug.debug_runtime import DebugPausedWorkerStatus
from zmqruntime import EndpointShutdownMode
from zmqruntime.shutdown import EndpointShutdownService
from arraypipe.execution.execution_state import ExecutionCancelled
from arraypipe.execution.execution_state import ExecutionCompletionPayload
from arraypipe.execution.execution_state import ExecutionFailed
from zmqruntime.messages import ExecutionRecord
from arraypipe.execution.session_events import ExecutionStateChanged
from arraypipe.execution.session_events import InitializationFailed
from arraypipe.execution.input_workspace import InputWorkspacePreparationResult
from arraypipe.execution.session_events import LogsCleared
from collections.abc import Mapping
from arraypipe.execution.orchestrator_states import OrchestratorCompileFailed
from arraypipe.execution.orchestrator_states import OrchestratorCompiled
from arraypipe.execution.orchestrator_states import OrchestratorExecFailed
from arraypipe.execution.orchestrator_states import OrchestratorExecuting
from arraypipe.execution.orchestrator_states import OrchestratorInitFailed
from arraypipe.execution.orchestrator_states import OrchestratorReady
from arraypipe.dataset_sources.source import PreparedWorkspaceSource
from arraypipe.execution.session_events import ProgressAdvanced
from arraypipe.execution.session_events import ProgressFinished
from arraypipe.execution.session_events import ProgressStarted
from arraypipe.execution.session_events import RunTimedOut
from arraypipe.execution.session_events import SelectionChanged
from arraypipe.runtime.zmq.zmq_auxiliary_params import TransportValue
from arraypipe.runtime.zmq.zmq_auxiliary_params import ZMQAuxiliaryExecutionParams
from arraypipe.runtime.zmq.zmq_execution_client import ZMQExecutionClient
from arraypipe.runtime.zmq.zmq_execution_submission import ZMQExecutionRequestBuilder
from arraypipe.runtime.observation_export_scope import ZMQRuntimeObservationExportScope
import asyncio
from arraypipe.execution.input_workspace import derived_workspace_root
from arraypipe.execution.input_workspace import mirror_input_workspace
from functools import partial
from arraypipe.session.compilation import run_blocking
from arraypipe.session.compilation import submit_compile
import threading
import time
from arraypipe.session.compilation import wait_for_compile
from zmqruntime.execution import CallbackExecutionStatusPollPolicy
from arraypipe.debug.debug_runtime import DebugExecutionConfig
from zmqruntime.execution import ExecutionStatusPoller
from zmqruntime.messages import MessageFields
from arraypipe.execution.execution_state import parse_terminal_status
from formbridge.services.zmq_server_info import BaseServerInfo
from formbridge.services.interval_snapshot_poller import CallbackIntervalSnapshotPollerPolicy
from arraypipe.session.datasets import DatasetRow
from arraypipe.dataset_sources.dataset_scopes import DatasetScopeKind
from arraypipe.dataset_sources.dataset_scopes import DatasetScopeOffer
from arraypipe.execution.session_events import DatasetStateChanged
from zmqruntime.progress import EventRegistryMutation
from formbridge.services.zmq_server_info import ExecutionServerInfo
from arraypipe.array_steps.function_step import FunctionStep
from formbridge.services.interval_snapshot_poller import IntervalSnapshotPoller
from collections.abc import Iterable
from collections.abc import Iterator
from arraypipe.execution.session_events import LiveMeasurementAvailable
from arraypipe.session.progress_notifications import LiveMeasurementAvailableNotification
from arraypipe.progress.live_measurements import LiveMeasurementPayloadError
from objectstate.object_state import ObjectState
from arraypipe.execution.orchestrator_states import OrchestratorCreated
from arraypipe.execution.session_events import PipelineChanged
from arraypipe.execution.session_events import PipelineImported
from arraypipe.orchestrator.orchestrator import PipelineOrchestrator
from arraypipe.dataset_sources.dataset_scopes import PreparedWorkspaceScope
from arraypipe.progress.types import ProgressEvent
from arraypipe.execution.session_events import RuntimeArtifactAvailable
from arraypipe.session.progress_notifications import RuntimeArtifactAvailableNotification
from arraypipe.progress.runtime_artifacts import RuntimeArtifactPayloadError
from arraypipe.progress.debug_projection import RuntimeProjectionBundle
from arraypipe.progress.debug_projection import RuntimeProjectionSource
from formbridge.services.scope_token_service import ScopeTokenService
from arraypipe.dataset_sources.source import SourceSelectionRole
from polystore.base import _create_storage_registry
from arraypipe.progress.types import as_execution_server_info
from contextlib import contextmanager
from arraypipe.session.progress import execution_server_status_text
from arraypipe.session.datasets import write_dataset_scope_ids
from types import ModuleType
from arraypipe.execution.orchestrator_states import OrchestratorState
from arraypipe.execution.session_events import (
    CompiledStateChanged,
    DatasetRunning,
    RuntimeProjectionChanged,
    SessionEvent,
    SessionEventRecord,
)
from arraypipe.progress.debug_projection import DebugProjectionSource
from arraypipe.progress.debug_projection import DebugRuntimeProjectionBuilder
from arraypipe.progress.execution_runtime_projection import build_execution_runtime_projection

logger = logging.getLogger(__name__)


class Session:
    """Datasets, their pipelines and executions, and the events they emit."""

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

    _poller: ClassVar[ExecutionStatusPoller] = ExecutionStatusPoller()
    _engine: ClassVar[BatchSubmitWaitEngine[DatasetPipelineRequest]] = BatchSubmitWaitEngine()
    def __init__(
        self,
        *,
        transport_config: CheckoutZMQConfig,
        global_config: GlobalPipelineConfig,
        main_thread: MainThread,
        progress_interval_seconds: float = 1 / 30,
        dataset_access: DatasetAccess = UnrestrictedDatasetAccess(),
        workspace_root: Path | None = None,
    ) -> None:
        self.main_thread = main_thread
        self.dataset_access = dataset_access
        self.workspace_root = (
            Application.active().xdg_paths().data_dir(create=False) / "workspaces"
            if workspace_root is None
            else Path(workspace_root)
        )
        """Where workspaces for sources the session may not write are made."""
        self.renderer: Renderer = NoRenderer()
        self.event_log = SessionEventLog()
        self.global_config = global_config
        self.client = ZMQClientService(
            config=transport_config,
            status_callback=lambda status: self.publish(ServerConnectionChanged(status)),
            compatibility_callback=lambda compatibility: self.publish(
                ServerCompatibilityObserved(compatibility)
            ),
        )
        self._endpoint_status: Callable[[], EndpointStartupStatus] = (
            self._client_endpoint_status
        )

        self.selected_scope_ids: tuple[str, ...] = ()
        self.current_scope_id = ""
        self.compiled: dict[str, CompiledDataset] = {}
        self.init_pending: set[str] = set()
        self.compile_pending: set[str] = set()
        self._execution_state = ManagerExecutionState.IDLE
        self.batch = ExecutionBatchRuntime()
        self._batch_number = 0
        self.progress_tracker = registry()
        self.debug_sessions: dict[str, DebugSession] = {}
        self.debug_snapshots: dict[str, tuple[DebugSnapshot, ...]] = {}
        self.debug_terminal_summaries: dict[str, DebugTerminalSummary] = {}
        self.inspected_debug_sessions: dict[str, DebugSession] = {}
        """Debug sessions a client loaded from snapshots without running them."""
        self.runtime_projection = ExecutionRuntimeProjection()
        self.debug_runtime_projection = DebugRuntimeProjection.empty(
            self.runtime_projection
        )
        self.live_measurements = LiveMeasurementTable()
        self.submitted_executions: dict[str, SubmittedExecution] = {}
        self.finished_executions: dict[str, FinishedExecution] = {}

        self._debug_compile_artifacts: dict[str, str] = {}
        self._start_progress(interval_seconds=progress_interval_seconds)
        self._work = AsyncOperationExecutor()
        self._closed = False

        dataset_list_state()
        self._split_dataset_scopes()

    # -- operations and views -------------------------------------------------

    def attach_renderer(self, renderer: Renderer) -> None:
        self.renderer = renderer

    def start(self, work: Callable[..., object], *args, **kwargs):
        """Run one coroutine function on the session's worker pool."""

        future = self._work.submit(work, *args, **kwargs)

        def report_failure(completed) -> None:
            if completed.cancelled():
                return
            error = completed.exception()
            if error is not None:
                logger.error("Session work failed: %s", error, exc_info=error)
                self.publish(ErrorReported(str(error)))

        future.add_done_callback(report_failure)
        return future

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self.close_progress()
        self._work.close()
        self.disconnect_client()

    # -- configuration --------------------------------------------------------

    def set_transport_config(self, config: CheckoutZMQConfig) -> None:
        self.client.set_config(config)

    def bind_endpoint_observations(
        self, provider: Callable[[], EndpointObservationSnapshot]
    ) -> None:
        """Read endpoint readiness from a shared observer (the server browser)."""

        self._endpoint_status = lambda: provider().status_for_port(
            self.client.config.default_port
        )
        self.publish(AvailabilityChanged())

    def endpoint_status(self) -> EndpointStartupStatus:
        return self._endpoint_status()

    def _client_endpoint_status(self) -> EndpointStartupStatus:
        if self.client.has_client():
            return EndpointStartupStatus(
                phase=EndpointStartupPhase.CONNECTED, message="Connected"
            )
        return EndpointStartupStatus(
            phase=EndpointStartupPhase.DISCONNECTED, message="Not connected"
        )

    def adopt_global_config(self, config: GlobalPipelineConfig) -> None:
        """A saved global config: every dataset now resolves against it."""

        self.global_config = config
        set_global_config(GlobalPipelineConfig, config)
        for scope_id in dataset_scope_ids():
            orchestrator = ObjectStateRegistry.get_object(scope_id)
            if orchestrator is not None:
                self.publish(
                    DatasetConfigChanged(scope_id, orchestrator.get_effective_config())
                )

    def apply_global_config(self, config: GlobalPipelineConfig) -> None:
        """Write ``config`` into the global ObjectState and adopt it."""

        self.require_definition_mutation_allowed()
        global_state = ObjectStateRegistry.get_by_scope("")
        if global_state is not None:
            global_state.update_object_instance(config)
        self.adopt_global_config(config)
        self.publish(GlobalConfigChanged(config))

    def apply_dataset_configs(self, configs: dict[str, PipelineConfig]) -> None:
        for scope_id in configs:
            self.require_definition_mutation_allowed(scope_id)
        for scope_id, config in configs.items():
            orchestrator = self.orchestrator(scope_id)
            orchestrator.apply_pipeline_config(config)
            state = ObjectStateRegistry.get_by_scope(scope_id)
            if state is None or not isinstance(state.saved_object, PipelineConfig):
                raise RuntimeError(
                    "A dataset PipelineConfig update needs the dataset's ObjectState "
                    f"delegated to a PipelineConfig; scope {scope_id!r} has none."
                )
            state.update_object_instance(config)
            self.publish(
                DatasetConfigChanged(scope_id, orchestrator.get_effective_config())
            )

    def set_pipeline_document(self, scope_id: str, document: PipelineDocument) -> None:
        """Replace one dataset's steps and PipelineConfig with a document's."""

        self.require_definition_mutation_allowed(scope_id)
        self.apply_dataset_configs({scope_id: document.pipeline_config})
        PipelineObjectStateBinding.for_dataset(
            scope_id, register=False
        ).update_steps(list(document.pipeline_steps))
        PipelineObjectStateBinding.for_dataset(scope_id).commit()
        self.pipeline_changed(scope_id)
        self.publish(
            StatusReported(f"Pipeline updated with {len(document.pipeline_steps)} steps")
        )

    def set_pipeline_source(self, scope_id: str, source: str) -> None:
        self.set_pipeline_document(scope_id, PipelineDocumentCodec.from_source(source))

    def load_pipeline_file(self, scope_id: str, path: Path | str) -> None:
        file_path = self.dataset_access.require_readable(Path(path))
        self.set_pipeline_document(
            scope_id, PipelineImporter.for_path(file_path).read(file_path)
        )

    def load_example_pipeline(self, scope_id: str) -> None:
        """Replace the dataset's pipeline with the application's example pipeline."""

        self.set_pipeline_source(scope_id, inspect.getsource(self.example_pipeline))

    async def run_debug(
        self,
        scope_id: str,
        *,
        command_type: type[DebugCommandType] = RunDebugCommand,
        snapshot_store_backend: str | None = None,
        selected_source_group: str | None = None,
        pause_step_indices: tuple[int, ...] = (),
        start_step_index: int = 0,
        start_after_invocation_key: str | None = None,
    ) -> None:
        """Start a debug run, or send a command to the dataset's debug worker."""

        active = self.debug_sessions.get(scope_id)
        if active is not None:
            self.debug_sessions[scope_id] = active.with_command(command_type)
            await self.send_debug_worker_command(
                debug_session_id=active.debug_session_id,
                command_type=command_type,
            )
            command_type.handle_run_debug(scope_id, self)
            return

        self.require_execution_allowed((scope_id,))
        debug_session = DebugSession.create(subject_id=scope_id, command_type=command_type)
        self.debug_sessions[scope_id] = debug_session
        root = DatasetScope.parse(scope_id).root
        snapshot_root = (
            root if root.is_dir() else root.parent
        ) / f".{Application.active().name}_debug"
        self._begin_batch((scope_id,))
        try:
            await self.connect_client()
            self.reset_progress_for_new_batch()
            self.publish(StatusReported(f"Compiling debug run for {scope_id}..."))
            debug_request = DebugRunRequest(
                debug_session_id=debug_session.debug_session_id,
                snapshot_store_ref=str(snapshot_root),
                snapshot_store_backend=snapshot_store_backend,
                command_type=command_type,
                selected_source_group=selected_source_group,
                pause_step_indices=tuple(pause_step_indices),
                start_step_index=start_step_index,
                start_after_invocation_key=start_after_invocation_key,
                replay_mode=PersistentPausedWorkerReplay,
            )
            request = dataset_pipeline_request(scope_id, self.global_config)
            artifact_id = await self.debug_compile_artifact_id(request, debug_request)
            self.publish(StatusReported(f"Submitting debug run for {scope_id}..."))
            await self.submit_debug(
                request,
                compile_artifact_id=artifact_id,
                debug_config=debug_request.execution_config,
            )
        except Exception as error:
            logger.error("Failed to execute debug run: %s", error, exc_info=True)
            self.publish(ErrorReported(f"Failed to execute debug run: {error}"))
            await self.handle_execution_failure()

    def record_debug_snapshot(
        self,
        notification: DebugSnapshotAvailableNotification,
    ) -> None:
        scope_id = notification.progress_event.subject_id
        notification.for_notification_record_debug_snapshot(scope_id, self)
        active = self.debug_sessions.get(scope_id)
        if active is not None:
            context = notification.debug_context
            self.debug_sessions[scope_id] = active.with_snapshot_store(
                snapshot_store_ref=context.snapshot_store_ref,
                snapshot_store_backend=context.snapshot_store_backend,
                axis_id=notification.progress_event.axis_id,
            ).with_cursor(context.cursor)
        self.publish(DebugSnapshotAvailable(notification))

    def displayed_debug_session(self, scope_id: str) -> DebugSession | None:
        """The running debug session, else the one loaded from a snapshot."""

        active = self.debug_sessions.get(scope_id)
        if active is not None:
            return active
        if scope_id in self.debug_terminal_summaries:
            return None
        return self.inspected_debug_sessions.get(scope_id)

    def inspect_debug_snapshot(
        self,
        notification: DebugSnapshotAvailableNotification,
        snapshot: DebugSnapshot,
    ) -> None:
        """Move the displayed debug cursor to a snapshot a client opened."""

        event = notification.progress_event
        context = notification.debug_context
        scope_id = event.subject_id
        active = self.debug_sessions.get(scope_id)
        summary = self.debug_terminal_summaries.get(scope_id)
        if active is not None:
            self.debug_sessions[scope_id] = active.with_snapshot_store(
                snapshot_store_ref=context.snapshot_store_ref,
                snapshot_store_backend=context.snapshot_store_backend,
                axis_id=event.axis_id,
            ).with_cursor(context.cursor)
        elif summary is not None and summary.debug_session_id == context.debug_session_id:
            self.inspected_debug_sessions.pop(scope_id, None)
            self.debug_terminal_summaries[scope_id] = summary.with_snapshot(
                snapshot=snapshot,
                snapshot_id=context.snapshot_id,
                snapshot_store_ref=context.snapshot_store_ref,
                snapshot_store_backend=context.snapshot_store_backend,
            )
        else:
            self.inspected_debug_sessions[scope_id] = DebugSession(
                debug_session_id=context.debug_session_id,
                subject_id=scope_id,
                axis_id=event.axis_id,
                snapshot_store_ref=context.snapshot_store_ref,
                snapshot_store_backend=context.snapshot_store_backend,
            ).with_cursor(context.cursor)
        self.refresh()

    def debug_context(self, scope_id: str) -> DebugSessionProjectionContext:
        return DebugSessionProjectionContext(
            target=DebugSessionTargetState(
                current_dataset_scope_id=scope_id,
                pipeline_scope_id=PipelineScopeIdentity.from_dataset_scope(scope_id).scope_id,
                initialized=self.is_initialized(scope_id),
                compiled=scope_id in self.compiled,
                terminal_status=(
                    None
                    if (status := self.batch[scope_id].terminal_status) is None
                    else status.name
                ),
            ),
            session=self.displayed_debug_session(scope_id),
            terminal_summary=self.debug_terminal_summaries.get(scope_id),
            pause_boundaries=DebugPauseBoundaryState(
                pause_step_indices=tuple(
                    index
                    for index, step in enumerate(self.pipeline_steps(scope_id))
                    if step.debug_pause
                )
            ),
            snapshots=self.debug_snapshots.get(scope_id, ()),
            manager_execution_state=self.execution_state,
        )

    def current_debug_context(self) -> DebugSessionProjectionContext | None:
        if not self.current_scope_id:
            return None
        return self.debug_context(self.current_scope_id)

    async def connect_client(self) -> ZMQExecutionClient:
        return await self.client.connect(
            progress_callback=self.on_progress,
            persistent=self.client.config.persistent,
        )

    async def ensure_server(self) -> bool:
        await self.connect_client()
        return True

    def mirrored_workspace(self, source_root: Path) -> InputWorkspacePreparationResult:
        """A fresh workspace over a source the session must not write into."""

        workspace = mirror_input_workspace(
            source_root, derived_workspace_root(source_root, self.workspace_root)
        )
        logger.info("Initializing %s in workspace %s", source_root, workspace)
        return InputWorkspacePreparationResult(
            original_source_root=source_root,
            execution_dataset_root=workspace,
        )

    async def initialize_datasets(self, scope_ids: tuple[str, ...]) -> None:
        set_global_config(GlobalPipelineConfig, self.global_config)
        for scope_id in scope_ids:
            self.require_work_allowed(scope_id)
        self.init_pending.update(scope_ids)
        self.refresh()
        self.publish(ProgressStarted(len(scope_ids)))
        done = 0

        async def initialize(scope_id: str) -> None:
            nonlocal done
            scope = DatasetScope.parse(scope_id)
            if ObjectStateRegistry.get_object(scope_id) is None:
                self.main_thread.call(lambda: self._create_orchestrator(scope))
            orchestrator = self.orchestrator(scope_id)

            async def run_init() -> None:
                self.publish(DatasetsChanged())

                def run() -> InputWorkspacePreparationResult | None:
                    set_global_config(GlobalPipelineConfig, self.global_config)
                    workspace = scope.prepare_input_workspace()
                    if workspace is None and not self.dataset_access.initializes_in_place(
                        scope.root
                    ):
                        workspace = self.mirrored_workspace(scope.root)
                    if workspace is not None:
                        orchestrator.bind_input_workspace(workspace)
                    orchestrator.initialize()
                    return workspace

                try:
                    workspace = await asyncio.get_running_loop().run_in_executor(
                        None, run
                    )
                except Exception as error:
                    logger.error(
                        "Failed to initialize %s: %s", scope_id, error, exc_info=True
                    )
                    self.init_pending.discard(scope_id)
                    self.set_dataset_state(scope_id, OrchestratorInitFailed)
                    self.publish(
                        InitializationFailed(scope_id, scope.display_name, str(error))
                    )
                else:
                    self.init_pending.discard(scope_id)
                    if workspace is not None:
                        self.main_thread.call(
                            partial(self.import_workspace_pipeline, scope_id, workspace)
                        )
                    self.set_dataset_state(scope_id, OrchestratorReady)
                    if scope_id == self.current_scope_id or not self.current_scope_id:
                        self.main_thread.call(
                            lambda: self._reselect(scope_id)
                        )

            await orchestrator.state.initialize_dataset(
                self, scope_id, scope, orchestrator, run_init
            )
            done += 1
            self.publish(ProgressAdvanced(done))

        try:
            await asyncio.gather(*(initialize(scope_id) for scope_id in scope_ids))
        finally:
            self.init_pending.difference_update(scope_ids)
            self.refresh()
            self.publish(ProgressFinished())

        states = [
            orchestrator.state
            for scope_id in scope_ids
            if (orchestrator := ObjectStateRegistry.get_object(scope_id)) is not None
        ]
        succeeded = sum(state.counts_as_initialized_ready for state in states)
        failed = sum(state.counts_as_init_failed for state in states)
        self.publish(
            StatusReported(
                f"Successfully initialized {succeeded} dataset(s)"
                if failed == 0
                else f"Initialized {succeeded} dataset(s), {failed} error(s)"
            )
        )

    def _reselect(self, scope_id: str) -> None:
        """Re-announce the current dataset once its initialization changes it."""

        if self.current_scope_id == scope_id:
            self.publish(SelectionChanged(self.selected_scope_ids, scope_id))
        else:
            self.select((scope_id,))

    def _begin_batch(self, scope_ids: tuple[str, ...]) -> int:
        self.require_execution_allowed(scope_ids)
        self.batch.begin_batch(scope_ids)
        self.execution_state = ManagerExecutionState.RUNNING
        self._batch_number += 1
        return self._batch_number

    def _arm_run_deadline(
        self,
        batch_number: int,
        scope_ids: tuple[str, ...],
        wait_timeout_ms: int,
    ) -> None:
        """Force-stop this batch if it is still running when the timeout passes."""

        timer = threading.Timer(
            wait_timeout_ms / 1000,
            lambda: self.main_thread.post(
                lambda: self._run_deadline_passed(batch_number, scope_ids, wait_timeout_ms)
            ),
        )
        timer.daemon = True
        timer.start()

    def _run_deadline_passed(
        self,
        batch_number: int,
        scope_ids: tuple[str, ...],
        wait_timeout_ms: int,
    ) -> None:
        if batch_number != self._batch_number or not self.execution_state.busy:
            return
        self.publish(RunTimedOut(scope_ids, wait_timeout_ms))
        if self.execution_state.run_button_enabled(True):
            self.stop_execution(force=True)

    async def run_datasets(
        self,
        scope_ids: tuple[str, ...],
        *,
        auxiliary_params: ZMQAuxiliaryExecutionParams | None = None,
        submit_prepared: Callable[
            [ZMQExecutionClient, ZMQExecutionRequestBuilder], dict
        ] = ZMQExecutionClient.submit_prepared_pipeline,
        wait_timeout_ms: int | None = None,
    ) -> None:
        """Compile then submit every dataset in one execution batch.

        ``submit_prepared`` submits each compiled request; ``wait_timeout_ms``
        bounds the batch after submission, then the session force-stops it.
        """

        batch_number = self._begin_batch(scope_ids)
        try:
            self.reset_progress_for_new_batch()
            self.live_measurements.clear()
            self.publish(LogsCleared())
            await self.connect_client()
            for scope_id in scope_ids:
                self.debug_terminal_summaries.pop(scope_id, None)
                self.set_dataset_state(scope_id, OrchestratorExecuting)
            self.publish(
                StatusReported(
                    f"Compiling {len(scope_ids)} dataset(s) before execution..."
                )
            )
            requests = [
                dataset_pipeline_request(scope_id, self.global_config)
                for scope_id in scope_ids
            ]
            artifacts = await self.compile_before_execution(requests)
            self.publish(
                StatusReported(
                    f"Compilation complete. Submitting {len(requests)} dataset(s) "
                    "for execution..."
                )
            )
            for request in requests:
                await self.submit_execution(
                    request,
                    compile_artifact_id=artifacts[request.scope_id],
                    auxiliary_params=auxiliary_params,
                    submit_prepared=submit_prepared,
                )
            if wait_timeout_ms is not None:
                self._arm_run_deadline(batch_number, scope_ids, wait_timeout_ms)
        except Exception as error:
            logger.error("Failed to execute datasets: %s", error, exc_info=True)
            self.publish(ErrorReported(f"Failed to execute: {error}"))
            await self.handle_execution_failure()

    def observation_export_params(
        self,
        export_path: str,
        export_scope: type[ZMQRuntimeObservationExportScope],
    ) -> ZMQAuxiliaryExecutionParams:
        """Runtime observation export options for a run, under the access policy."""

        scope = export_scope
        scope.check_export_path(export_path)
        path = self.dataset_access.require_writable(Path(export_path))
        if path.exists():
            raise FileExistsError(f"Runtime observation export path already exists: {path}")
        return ZMQAuxiliaryExecutionParams.for_observation_export(
            export_path=path,
            export_scope=scope,
        )

    def stop_execution(self, force: bool | None = None) -> None:
        self.execution_state, force_kill = self.execution_state.stop_request(force)
        self.shut_down_execution_server(force=force_kill)

    def record_finished_execution(self, execution_id: str, payload: dict) -> None:
        """Keep an ordinary execution's submission and server record together."""

        submitted = self.submitted_executions.pop(execution_id, None)
        if submitted is None:
            return
        self.finished_executions[execution_id] = FinishedExecution(
            scope_id=submitted.scope_id,
            request=submitted.request,
            record=ExecutionRecord.from_dict(payload),
            endpoint=submitted.endpoint,
        )

    def finish_dataset_execution(
        self,
        completion: ExecutionCompletionPayload,
        scope_id: str,
    ) -> None:
        """Record one dataset's terminal status (from any thread)."""

        self.main_thread.post(lambda: self._finish_dataset_execution(completion, scope_id))

    def _finish_dataset_execution(
        self,
        completion: ExecutionCompletionPayload,
        scope_id: str,
    ) -> None:
        status = completion.status
        logger.info("Dataset %s finished with status %s", scope_id, status.name)
        self.batch[scope_id].mark_terminal(status)
        try:
            self.set_dataset_state(scope_id, status.orchestrator_state)
            self.publish(StatusReported(f"{status.status_prefix} {scope_id}"))
            status.answer_auto_add_output_dataset(self, scope_id, completion, logger)
            self._close_debug_session(scope_id)
        finally:
            self.retire_execution_tracking(scope_id)
            if self.execution_state.stop_pending and self.batch.all_batch_terminal():
                self.execution_state = ManagerExecutionState.IDLE
            self.check_all_completed()
            self.refresh()
        self.publish(DatasetExecutionFinished(scope_id, completion))
        status.answer_emit_failure(completion, self, scope_id, ErrorReported)

    def _add_output_dataset(
        self,
        source_scope_id: str,
        completion: ExecutionCompletionPayload,
    ) -> None:
        """Add the computed output root as a dataset when the run asks for it."""

        output_root = completion.output_dataset.auto_add_output_root()
        if output_root is None:
            return
        if output_root in self.dataset_scope_ids():
            return
        DatasetRootRule.for_dataset(output_root).handle_add_output_dataset(output_root)
        self._add_scopes(
            (DatasetScope.of_root(output_root),),
            label="add output dataset",
            source_role=PreparedWorkspaceSource,
        )
        logger.info("Added output dataset %s (from %s)", output_root, source_scope_id)

    def finish_batch(self, completed_count: int, failed_count: int) -> None:
        self.execution_state = ManagerExecutionState.IDLE
        summary = f"All done: {completed_count} completed, {failed_count} failed"
        summary += self.summarize_finished_batch(completed_count)
        self.publish(StatusReported(summary))
        self.publish(BatchFinished(completed_count, failed_count))
        self.refresh()

    async def compile_datasets(self, scope_ids: tuple[str, ...]) -> None:
        session = self
        for scope_id in scope_ids:
            session.require_work_allowed(scope_id)
        for scope_id in scope_ids:
            previous_execution_id = session.batch[scope_id].supersede_terminal()
            if previous_execution_id is not None:
                session.progress_tracker.clear_execution(previous_execution_id)
        session.mark_compile_pending(scope_ids)
        try:
            try:
                client = await session.connect_client()
            except Exception as error:
                # Without a server no dataset compiles: say so per dataset, so
                # whoever waits for the compilation stops waiting.
                for scope_id in scope_ids:
                    self._compile_failed(scope_id, error)
                raise
            session.publish(
                StatusReported(f"Queueing compilation for {len(scope_ids)} dataset(s)...")
            )
            requests: list[DatasetPipelineRequest] = []
            for scope_id in scope_ids:
                try:
                    requests.append(
                        dataset_pipeline_request(scope_id, session.global_config)
                    )
                except Exception as error:
                    self._compile_failed(scope_id, error)

            waiting_announced = False

            def on_wait_start(_request, _index: int, total: int) -> None:
                nonlocal waiting_announced
                if not waiting_announced:
                    waiting_announced = True
                    session.publish(
                        StatusReported(
                            f"Queued {total} compilation job(s). Waiting for completion..."
                        )
                    )

            def on_wait_success(request, _execution_id, _index, _total) -> None:
                session.set_dataset_state(request.scope_id, OrchestratorCompiled)
                logger.info("Successfully compiled %s", request.scope_id)

            def on_failure(request, error, _index, _total) -> None:
                self._compile_failed(request.scope_id, error)

            def on_wait_finally(request, _index, _total) -> None:
                session.clear_compile_pending((request.scope_id,))

            await self._engine.run(
                requests,
                self._policy(
                    client,
                    fail_fast=False,
                    on_submit_error=on_failure,
                    on_wait_start=on_wait_start,
                    on_wait_success=on_wait_success,
                    on_wait_error=on_failure,
                    on_wait_finally=on_wait_finally,
                ),
            )
        finally:
            session.clear_compile_pending(scope_ids)
        session.publish(
            StatusReported(f"Compilation completed for {len(scope_ids)} dataset(s)")
        )

    async def compile_before_execution(
        self,
        requests: list[DatasetPipelineRequest],
        config_params: Mapping[str, dict[str, TransportValue]] = {},
    ) -> dict[str, str]:
        """Compile every request; return compile artifact ids by scope id."""

        session = self
        client = session.client.require_client()
        requests = [
            request.with_config_params(config_params.get(request.scope_id))
            for request in requests
        ]
        waiting_announced = False

        def on_wait_start(_request, _index, _total) -> None:
            nonlocal waiting_announced
            if not waiting_announced:
                waiting_announced = True
                session.publish(
                    StatusReported(
                        f"Queued {len(requests)} compile job(s) before execution. "
                        "Waiting for completion..."
                    )
                )
            session.publish(DatasetsChanged())

        def on_wait_success(request, _execution_id, index, total) -> None:
            session.publish(StatusReported(f"Compiled {index}/{total}: {request.scope_id}"))
            session.publish(DatasetsChanged())

        def on_failure(request, error, _index, _total) -> None:
            if session.execution_state.stop_pending:
                logger.info(
                    "Compile-before-execution cancelled for %s during stop: %s",
                    request.scope_id,
                    error,
                )
                return
            logger.error(
                "Compile-before-execution failed for %s: %s",
                request.scope_id,
                error,
                exc_info=True,
            )
            session.batch[request.scope_id].mark_terminal(ExecutionFailed)
            session.publish(ErrorReported(f"Compile failed for {request.scope_id}: {error}"))
            session.publish(DatasetsChanged())

        return await self._engine.run(
            requests,
            self._policy(
                client,
                fail_fast=True,
                on_submit_success=lambda request, execution_id, _i, _t: (
                    session.batch[request.scope_id].record_execution(execution_id)
                ),
                on_submit_error=on_failure,
                on_wait_start=on_wait_start,
                on_wait_success=on_wait_success,
                on_wait_error=on_failure,
            ),
        )

    def _policy(self, client, *, fail_fast: bool, **callbacks):
        return CallbackBatchSubmitWaitPolicy(
            submit_fn=lambda request: self._submit(client, request),
            wait_fn=lambda execution_id, request: self._wait(
                client, execution_id, request
            ),
            job_key_fn=lambda request: request.scope_id,
            fail_fast_submit_value=fail_fast,
            fail_fast_wait_value=fail_fast,
            **{f"{name}_fn": callback for name, callback in callbacks.items()},
        )

    async def _submit(self, client, request: DatasetPipelineRequest) -> str:
        self.clear_compiled(request.scope_id)
        return await submit_compile(client, request)

    async def _wait(self, client, execution_id: str, request: DatasetPipelineRequest) -> None:
        try:
            inspection = await wait_for_compile(
                client,
                execution_id=execution_id,
                scope_id=request.scope_id,
            )
        finally:
            self.progress_tracker.clear_execution(execution_id)
        self.set_compiled(
            request.scope_id,
            CompiledDataset(
                compile_artifact_id=execution_id,
                steps=tuple(request.steps),
                inspection=inspection,
            ),
        )

    def _compile_failed(self, scope_id: str, error: Exception) -> None:
        logger.error("COMPILATION ERROR: %s: %s", scope_id, error, exc_info=True)
        session = self
        session.clear_compile_pending((scope_id,))
        session.set_dataset_state(scope_id, OrchestratorCompileFailed)
        session.publish(
            CompilationFailed(scope_id, session.dataset_name(scope_id), str(error))
        )

    async def debug_compile_artifact_id(
        self,
        request: DatasetPipelineRequest,
        debug_request: DebugRunRequest,
    ) -> str:
        debug_compile_request = request.with_config_params(
            debug_request.compile_config_params
        )
        signature = ZMQExecutionRequestBuilder.from_task(
            debug_compile_request.submission()
        ).request_payload.debug_replay_signature
        retains = debug_request.replay_mode.retains_compile_artifact
        if retains and signature in self._debug_compile_artifacts:
            artifact_id = self._debug_compile_artifacts[signature]
            logger.info(
                "Reusing debug compile artifact: dataset=%s artifact_id=%s",
                request.scope_id,
                artifact_id,
            )
            return artifact_id
        artifacts = await self.compile_before_execution(
            [request],
            {request.scope_id: debug_request.compile_config_params},
        )
        artifact_id = artifacts[request.scope_id]
        if retains:
            self._debug_compile_artifacts[signature] = artifact_id
        return artifact_id

    async def _run_debug_client_call(
        self,
        operation: Callable[[ZMQExecutionClient], DebugClientResultT],
        *,
        status_message: Callable[[DebugClientResultT], str],
    ) -> DebugClientResultT:
        client = self.client.require_client()
        result = await run_blocking(lambda: operation(client))
        self.publish(StatusReported(status_message(result)))
        return result

    async def send_debug_worker_command(
        self,
        *,
        debug_session_id: str,
        command_type: type[DebugCommandType],
    ) -> DebugPausedWorkerStatus:
        return await self._run_debug_client_call(
            lambda client: client.send_debug_worker_command(
                debug_session_id=debug_session_id,
                command_type=command_type,
            ).worker,
            status_message=lambda status: (
                f"Debug worker {status.state.name} for session {debug_session_id[:8]}"
            ),
        )

    async def inspect_debug_runtime(self, *, debug_session_id: str):
        return await self._run_debug_client_call(
            lambda client: client.get_debug_runtime_inspection(
                debug_session_id=debug_session_id,
            ),
            status_message=lambda _view_model: (
                f"Loaded runtime inspection for session {debug_session_id[:8]}"
            ),
        )

    async def export_debug_artifact(
        self,
        *,
        debug_session_id: str,
        artifact_ref: DebugArtifactRef,
        export_root: str,
        snapshot_store_ref: str | None,
        snapshot_store_backend: str | None,
    ) -> DebugArtifactExportResponse:
        return await self._run_debug_client_call(
            lambda client: client.export_debug_artifact(
                debug_session_id=debug_session_id,
                artifact_ref=artifact_ref,
                export_root=export_root,
                snapshot_store_ref=snapshot_store_ref,
                snapshot_store_backend=snapshot_store_backend,
            ),
            status_message=lambda response: (
                f"Exported debug artifact to {response.exported_ref}"
            ),
        )

    def _close_debug_session(self, scope_id: str) -> None:
        active = self.debug_sessions.pop(scope_id, None)
        if active is None or active.subject_id != scope_id:
            return
        terminal_status = self.batch[scope_id].terminal_status
        if terminal_status is None:
            self.debug_terminal_summaries.pop(scope_id, None)
        else:
            summary = DebugTerminalSummary.from_session(
                active,
                terminal_status=terminal_status.name,
                completed_at_unix=time.time(),
            )
            snapshots = self.debug_snapshots.get(scope_id, ())
            latest = snapshots[-1] if snapshots else None
            self.debug_terminal_summaries[scope_id] = (
                summary
                if latest is None
                else summary.with_snapshot(
                    snapshot=latest,
                    snapshot_id=latest.snapshot_id,
                    snapshot_store_ref=active.snapshot_store_ref,
                    snapshot_store_backend=active.snapshot_store_backend,
                )
            )
        self.publish(ExecutionStateChanged(self.execution_state))

    def _shutdown_service(self) -> EndpointShutdownService:
        config = self.client.config
        return EndpointShutdownService.for_endpoint(
            config,
            config.client_endpoint(config.default_port),
        )

    def check_all_completed(self) -> None:
        session = self
        if not session.execution_state.busy:
            return
        if not session.batch.all_batch_terminal():
            return
        completed, failed = session.batch.terminal_counts()
        session.main_thread.post(lambda: session.finish_batch(completed, failed))

    async def handle_execution_failure(self) -> None:
        session = self
        if session.execution_state.stop_pending:
            # The batch was stopped (for example while it was still compiling):
            # the error is the stop arriving, so its datasets end cancelled.
            self.cancel_active_datasets()
        else:
            for scope_id in tuple(session.batch.active_datasets):
                session.batch[scope_id].mark_terminal(ExecutionFailed)
                session.set_dataset_state(scope_id, OrchestratorExecFailed)
        session.execution_state = ManagerExecutionState.IDLE
        try:
            await session.client.disconnect()
        except Exception as error:
            logger.warning("Error disconnecting old client: %s", error)
        session.refresh()

    def shut_down_execution_server(self, force: bool = False) -> None:
        session = self
        port = session.client.config.default_port
        shutdown_service = self._shutdown_service()

        def shut_down_server() -> None:
            try:
                result = shutdown_service.shutdown_ports(
                    ports=[port],
                    mode=EndpointShutdownMode.from_force(force),
                )
                if not result.succeeded:
                    if session.execution_state.suppresses_stop_failure:
                        logger.info(
                            "Suppressing stale stop failure while stop is already "
                            "terminalizing: %s",
                            result.failure_message,
                        )
                        self.cancel_active_datasets()
                        return
                    session.publish(ErrorReported(result.failure_message))
                    return
                self.cancel_active_datasets()
            except Exception as error:
                logger.error("Error stopping server: %s", error)
                session.publish(ErrorReported(f"Error stopping execution: {error}"))

        threading.Thread(target=shut_down_server, daemon=True).start()
        if force:
            self.cancel_active_datasets()
            threading.Thread(target=self.disconnect_client, daemon=True).start()

    def cancel_active_datasets(self) -> None:
        session = self
        for scope_id in session.batch.active_datasets:
            session.finish_dataset_execution(
                ExecutionCancelled.completion_payload(
                    execution_id=session.batch[scope_id].execution_id,
                    execution_payload={},
                ),
                scope_id,
            )

    def disconnect_client(self) -> None:
        try:
            self.client.disconnect_sync()
        except Exception as error:
            logger.warning("Error disconnecting ZMQ client: %s", error)

    async def submit_execution(
        self,
        request: DatasetPipelineRequest,
        *,
        compile_artifact_id: str,
        auxiliary_params: ZMQAuxiliaryExecutionParams | None,
        submit_prepared: Callable[
            [ZMQExecutionClient, ZMQExecutionRequestBuilder], dict
        ] = ZMQExecutionClient.submit_prepared_pipeline,
    ) -> None:
        """Submit an ordinary execution and keep what was submitted, for evidence."""

        inspection = self.compiled_inspection(request.scope_id)
        if inspection is None:
            raise RuntimeError(f"No compiled inspection for {request.scope_id}")
        if inspection.compile_artifact_id != compile_artifact_id:
            raise RuntimeError(
                f"Compiled inspection {inspection.compile_artifact_id} does not "
                f"describe the submitted artifact {compile_artifact_id}"
            )
        self.dataset_access.admit_compiled_plan(inspection)
        client = self.client.require_client()
        prepared = ZMQExecutionRequestBuilder.from_task(
            request.submission(
                compile_artifact_id=compile_artifact_id,
                auxiliary_params=auxiliary_params,
            )
        )
        execution_id = await self._submit_request(
            request,
            compile_artifact_id=compile_artifact_id,
            send=lambda: submit_prepared(client, prepared),
            label="execution",
        )
        if execution_id is not None:
            self.submitted_executions[execution_id] = SubmittedExecution(
                scope_id=request.scope_id,
                request=prepared,
                endpoint=client.connected_endpoint,
            )

    async def submit_debug(
        self,
        request: DatasetPipelineRequest,
        *,
        compile_artifact_id: str,
        debug_config: DebugExecutionConfig,
    ) -> None:
        client = self.client.require_client()
        await self._submit_request(
            request,
            compile_artifact_id=compile_artifact_id,
            send=lambda: client.submit_debug_pipeline(
                request.submission(compile_artifact_id=compile_artifact_id),
                debug_config=debug_config,
            ),
            label="debug run",
        )

    async def _submit_request(
        self,
        request: DatasetPipelineRequest,
        *,
        compile_artifact_id: str,
        send: Callable[[], dict],
        label: str,
    ) -> str | None:
        session = self
        scope_id = request.scope_id
        response = await request.submit(
            label=label,
            send=send,
            compile_artifact_id=compile_artifact_id,
        )
        dataset_batch = session.batch[scope_id]
        if response.accepted:
            execution_id = response.require_execution_id(f"{label} submission")
            dataset_batch.record_execution(execution_id)
            session.publish(StatusReported(f"Submitted {label} for {scope_id}"))
            self.follow(execution_id, scope_id)
            return execution_id

        error_text = response.require_failure_text(f"{label} submission")
        logger.error("%s submission failed for %s: %s", label, scope_id, error_text)
        session.publish(ErrorReported(f"Submission failed for {scope_id}: {error_text}"))
        dataset_batch.mark_terminal(ExecutionFailed)
        session.set_dataset_state(scope_id, OrchestratorExecFailed)
        return None

    def follow(self, execution_id: str, scope_id: str) -> None:
        """Follow one execution on a background thread until it is terminal."""

        session = self

        class _ClientDisconnected(RuntimeError):
            pass

        def poll_status(polled_execution_id: str) -> dict:
            client = session.client.zmq_client
            if client is None:
                raise _ClientDisconnected("ZMQ client disconnected")
            return client.get_status(polled_execution_id)

        def current(execution: str) -> bool:
            current_id = session.batch[scope_id].execution_id
            if current_id != execution:
                logger.info(
                    "Ignoring stale status for %s: execution_id=%s current=%s",
                    scope_id,
                    execution,
                    current_id,
                )
                return False
            return True

        def on_terminal(terminal_id: str, status: str, payload: dict) -> None:
            session.record_finished_execution(terminal_id, payload)
            if current(terminal_id):
                session.finish_dataset_execution(
                    parse_terminal_status(status).completion_payload(
                        execution_id=terminal_id,
                        execution_payload=payload,
                    ),
                    scope_id,
                )

        def on_status_error(error_id: str, message: str) -> None:
            if current(error_id):
                session.finish_dataset_execution(
                    ExecutionFailed.completion_payload(
                        execution_id=error_id,
                        execution_payload={MessageFields.ERROR: message},
                    ),
                    scope_id,
                )

        def on_poll_exception(_execution_id: str, error: Exception) -> bool:
            if isinstance(error, _ClientDisconnected):
                return False
            logger.warning("Error polling status for %s: %s", scope_id, error)
            return True

        policy = CallbackExecutionStatusPollPolicy(
            poll_status_fn=poll_status,
            poll_interval_seconds_value=0.5,
            on_running_fn=lambda _id, _payload: session.dataset_running(scope_id),
            on_terminal_fn=on_terminal,
            on_status_error_fn=on_status_error,
            on_poll_exception_fn=on_poll_exception,
        )

        def run() -> None:
            try:
                self._poller.run(execution_id, policy)
            except Exception as error:
                logger.error(
                    "Error following execution for %s: %s",
                    scope_id,
                    error,
                    exc_info=True,
                )
                session.publish(ErrorReported(f"{scope_id}: {error}"))

        threading.Thread(target=run, daemon=True).start()

    def clear_execution_tracking(self, scope_id: str) -> None:
        execution_id = self.batch[scope_id].remove()
        if execution_id:
            self.clear_execution_progress(execution_id)

    def retire_execution_tracking(self, scope_id: str) -> None:
        execution_id = self.batch[scope_id].retire_execution()
        if execution_id:
            self.clear_execution_progress(execution_id)

    def pipeline_steps(self, scope_id: str) -> list[FunctionStep]:
        return PipelineObjectStateBinding.for_dataset(scope_id).steps()

    @staticmethod
    def step_scope_id(scope_id: str, step: FunctionStep) -> str:
        return ScopeTokenService.build_scope_id(scope_id, step)

    @contextmanager
    def _atomic_pipeline_step_mutation(
        self,
        scope_id: str,
        label: str,
    ) -> Iterator[list[FunctionStep]]:
        self.require_definition_mutation_allowed(scope_id)
        steps = self.pipeline_steps(scope_id)
        with ObjectStateRegistry.atomic(label):
            yield steps
        self.pipeline_changed(scope_id)

    def add_step(
        self,
        scope_id: str,
        staged_step: FunctionStep,
        edited_step: FunctionStep,
        staged_scope_id: str,
    ) -> None:
        """Append a step staged for editing, under the staged step's scope."""

        label = f"add step {edited_step.name}"
        with self._atomic_pipeline_step_mutation(scope_id, label) as steps:
            ScopeTokenService.transfer_token(scope_id, staged_step, edited_step)
            PipelineObjectStateBinding.for_dataset(
                scope_id, register=False
            ).update_steps([*steps, edited_step])
            ObjectStateRegistry.record_snapshot(label, staged_scope_id)
        self.publish(StatusReported(f"Added new step: {edited_step.name}"))

    def replace_step(
        self,
        scope_id: str,
        current_step: FunctionStep,
        edited_step: FunctionStep,
    ) -> None:
        self.require_definition_mutation_allowed(scope_id)
        PipelineObjectStateBinding.for_dataset(scope_id, register=False).replace_step(
            current_step, edited_step
        )
        self.pipeline_changed(scope_id)
        self.publish(StatusReported(f"Updated step: {edited_step.name}"))

    def move_step(self, scope_id: str, from_index: int, to_index: int) -> None:
        self.require_definition_mutation_allowed(scope_id)
        steps = self.pipeline_steps(scope_id)
        steps.insert(to_index, steps.pop(from_index))
        PipelineObjectStateBinding.for_dataset(scope_id, register=False).update_steps(
            steps
        )
        ObjectStateRegistry.record_snapshot("reorder steps", scope_id=scope_id)
        self.pipeline_changed(scope_id)

    def insert_steps(
        self,
        scope_id: str,
        index: int,
        new_steps: list[FunctionStep],
    ) -> None:
        names = ", ".join(step.name for step in new_steps)
        with self._atomic_pipeline_step_mutation(
            scope_id, f"paste {len(new_steps)} step(s): {names}"
        ) as steps:
            for step in new_steps:
                ScopeTokenService.ensure_token(scope_id, step)
            steps[index:index] = new_steps
            PipelineObjectStateBinding.for_dataset(
                scope_id, register=False
            ).update_steps(steps)

    def delete_steps(self, scope_id: str, step_scope_ids: Iterable[str]) -> None:
        doomed = set(step_scope_ids)
        self.require_definition_mutation_allowed(scope_id)
        steps = self.pipeline_steps(scope_id)
        kept = [step for step in steps if self.step_scope_id(scope_id, step) not in doomed]
        names = [step.name for step in steps if step not in kept]
        with self._atomic_pipeline_step_mutation(
            scope_id, f"delete steps {', '.join(names)}"
        ):
            for step_scope_id in doomed:
                ObjectStateRegistry.unregister_scope_and_descendants(step_scope_id)
            PipelineObjectStateBinding.for_dataset(
                scope_id, register=False
            ).update_steps(kept)

    def set_pipeline(self, scope_id: str, steps: list[FunctionStep]) -> None:
        """Replace one dataset's pipeline steps."""

        self.require_definition_mutation_allowed(scope_id)
        PipelineObjectStateBinding.for_dataset(scope_id, register=False).update_steps(
            list(steps)
        )
        self.pipeline_changed(scope_id)

    def pipeline_changed(self, scope_id: str) -> None:
        """A dataset's steps changed: its compilation no longer applies."""

        self.require_definition_mutation_allowed(scope_id)
        self.invalidate_compilation(scope_id)
        for sessions in (self.debug_sessions, self.inspected_debug_sessions):
            debug_session = sessions.get(scope_id)
            if debug_session is not None:
                sessions[scope_id] = debug_session.mark_dirty_from_cursor()
                sessions[scope_id].for_sessions_scope_id_pipeline_changed(self)
        self.publish(PipelineChanged(scope_id))
        self.publish(DatasetsChanged())

    def adopt_initialized_workspace(
        self, scope_id: str, orchestrator: PipelineOrchestrator
    ) -> None:
        """Finish pending init bookkeeping for an already-initialized dataset."""
        self.init_pending.discard(scope_id)
        workspace = orchestrator.input_workspace_preparation_result
        if workspace is not None:
            self.main_thread.call(
                partial(self.import_workspace_pipeline, scope_id, workspace)
            )

    def invalidate_compilation(self, scope_id: str) -> None:
        if scope_id in self.compiled:
            self.clear_compiled(scope_id)
        if self.batch[scope_id].is_active:
            return
        self.clear_execution_tracking(scope_id)
        orchestrator = ObjectStateRegistry.get_object(scope_id)
        if orchestrator is not None:
            orchestrator.state.on_compilation_invalidated(self, scope_id)

    def import_workspace_pipeline(
        self,
        scope_id: str,
        workspace: InputWorkspacePreparationResult,
    ) -> None:
        """Adopt the pipeline and config a prepared input workspace carries."""

        workspace.apply_to_session(self, scope_id)
        steps = workspace.pipeline_steps
        if steps is not None:
            if not steps:
                raise RuntimeError(f"Pipeline import produced no steps for {scope_id}.")
            PipelineObjectStateBinding.for_dataset(
                scope_id, register=False
            ).update_steps(list(steps))
            self.publish(
                StatusReported(
                    f"Imported {len(steps)} step(s) for {self.dataset_name(scope_id)}"
                )
            )
        self.publish(PipelineImported(scope_id))

    def import_initialized_pipelines(self) -> None:
        for scope_id in dataset_scope_ids():
            orchestrator = PipelineOrchestrator.registered_at(scope_id)
            if orchestrator is not None:
                workspace = orchestrator.input_workspace_preparation_result
                if workspace is not None:
                    self.import_workspace_pipeline(scope_id, workspace)

    def _start_progress(self, *, interval_seconds: float) -> None:
        self._progress_interval_seconds = interval_seconds
        self._debug_builder = None or DebugRuntimeProjectionBuilder()
        self._progress_dirty = threading.Event()
        self._progress_closed = threading.Event()
        self._registry_subscription = self.progress_tracker.subscribe_mutations(
            self._on_registry_mutation
        )
        self._server_info_poller = IntervalSnapshotPoller[ExecutionServerInfo](
            CallbackIntervalSnapshotPollerPolicy(
                fetch_snapshot_fn=self._fetch_server_info_snapshot,
                clone_snapshot_fn=lambda snapshot: snapshot,
                poll_interval_seconds_value=1.0,
                on_snapshot_changed_fn=lambda _snapshot: self.mark_progress_dirty(),
                on_poll_error_fn=lambda error: logger.debug(
                    "Server info poll failed: %s", error
                ),
            )
        )
        self._progress_thread = threading.Thread(
            target=self._run_progress, name="arraypipe-session-progress", daemon=True
        )
        self._progress_thread.start()

    def set_progress_interval(self, interval_seconds: float) -> None:
        self._progress_interval_seconds = interval_seconds

    def close_progress(self) -> None:
        self._progress_closed.set()
        self._progress_dirty.set()
        self._registry_subscription.release()

    def _run_progress(self) -> None:
        while not self._progress_closed.is_set():
            self._progress_closed.wait(self._progress_interval_seconds)
            if self._progress_closed.is_set():
                return
            client_connected = self.client.has_client()
            if not (self._progress_dirty.is_set() or client_connected):
                continue
            try:
                self.main_thread.post(self._progress_tick)
            except (RuntimeError, ValueError) as error:  # dispatcher closed during shutdown
                logger.debug("Progress tick not dispatched: %s", error)
                return

    def _progress_tick(self) -> None:
        if self.client.has_client():
            self._server_info_poller.tick()
        if self._progress_dirty.is_set():
            self.rebuild_runtime_projection()

    def reset_progress_for_new_batch(self) -> None:
        tracker = self.progress_tracker
        for execution_id in list(tracker.get_execution_ids()):
            tracker.clear_execution(execution_id)
        self.install_runtime_projection(RuntimeProjectionBundle.empty())
        self._server_info_poller.reset()
        self.mark_progress_dirty()

    def clear_execution_progress(self, execution_id: str) -> None:
        """Remove one execution's progress and rebuild the projection."""

        self.progress_tracker.clear_execution(execution_id)
        self.rebuild_runtime_projection()

    def rebuild_runtime_projection(self) -> None:
        """Rebuild the runtime projection from tracked events and publish it."""

        self._progress_dirty.clear()
        tracker = self.progress_tracker
        events_by_execution = {
            execution_id: tracker.get_events(execution_id)
            for execution_id in tracker.get_execution_ids()
        }
        server_info = self._server_info_poller.get_snapshot_copy()
        debug_context = self.current_debug_context()
        bundle = self.build(
            RuntimeProjectionSource(
                events_by_execution=events_by_execution,
                running_executions=(
                    () if server_info is None else server_info.running_execution_entries
                ),
                queued_executions=(
                    () if server_info is None else server_info.queued_execution_entries
                ),
                session=None if debug_context is None else debug_context.active_session,
                terminal_summary=(
                    None if debug_context is None else debug_context.terminal_summary
                ),
                snapshots=() if debug_context is None else debug_context.snapshots,
            )
        )
        self.install_runtime_projection(bundle)
        self.publish(
            StatusReported(execution_server_status_text(bundle.execution))
        )

    def on_progress(self, message: dict) -> None:
        session = self
        try:
            event = ProgressEvent.from_dict(message)
            if not session.progress_tracker.register_event(event.execution_id, event):
                return
            debug_notification = DebugSnapshotAvailableNotification.from_progress_event(
                event,
                zmq_client=session.client.zmq_client,
            )
            if debug_notification is not None:
                session.main_thread.post(
                    lambda: session.record_debug_snapshot(debug_notification)
                )
            try:
                live = LiveMeasurementAvailableNotification.from_progress_event(event)
            except LiveMeasurementPayloadError as error:
                logger.warning(
                    "Malformed live measurement progress context for "
                    "execution_id=%s axis_id=%s step_name=%s: %s",
                    event.execution_id,
                    event.axis_id,
                    event.step_name,
                    error,
                )
            else:
                if live is not None:
                    session.live_measurements.add_notification(live)
                    session.publish(LiveMeasurementAvailable(live))
            try:
                artifact = RuntimeArtifactAvailableNotification.from_progress_event(event)
            except RuntimeArtifactPayloadError as error:
                logger.warning(
                    "Malformed runtime artifact progress context for "
                    "execution_id=%s axis_id=%s step_name=%s: %s",
                    event.execution_id,
                    event.axis_id,
                    event.step_name,
                    error,
                )
            else:
                if artifact is not None:
                    session.publish(RuntimeArtifactAvailable(artifact))
        except Exception as error:
            logger.warning("Failed to parse/register progress event: %s", error)

    def _on_registry_mutation(
        self,
        _mutation: EventRegistryMutation[ProgressEvent],
    ) -> None:
        self.mark_progress_dirty()

    def mark_progress_dirty(self) -> None:
        self._progress_dirty.set()

    def _fetch_server_info_snapshot(self) -> ExecutionServerInfo:
        pong = self.client.require_client().get_server_info_snapshot()
        parsed = BaseServerInfo.from_response(pong)
        execution_info = as_execution_server_info(parsed)
        if execution_info is None:
            raise ValueError(
                f"Expected ExecutionServerInfo, got {type(parsed).__name__}"
            )
        return execution_info

    def dataset_scope_ids(self) -> list[str]:
        return dataset_scope_ids()

    def dataset_rows(self) -> list[DatasetRow]:
        return [DatasetRow.of(scope_id) for scope_id in dataset_scope_ids()]

    def dataset_name(self, scope_id: str) -> str:
        return DatasetScope.parse(scope_id).display_name

    def orchestrator(self, scope_id: str) -> PipelineOrchestrator:
        orchestrator = PipelineOrchestrator.registered_at(scope_id)
        if orchestrator is None:
            raise RuntimeError(f"Dataset {scope_id!r} has no orchestrator.")
        return orchestrator

    def is_initialized(self, scope_id: str) -> bool:
        orchestrator = PipelineOrchestrator.registered_at(scope_id)
        return (
            orchestrator is not None
            and orchestrator.state.has_completed_initialization
        )

    def require_definition_mutation_allowed_for_object_scope(self, scope_id: str) -> None:
        """Authorize an ObjectState mutation that may belong to a dataset."""

        if not scope_id:
            self.require_definition_mutation_allowed()
            return
        for row in self.dataset_rows():
            if row.scope.owns_object_state_scope(scope_id):
                self.require_definition_mutation_allowed(row.scope.scope_id)
                return

    def add_dataset_roots(
        self,
        roots: Iterable[Path | str],
        execution_root: Path | str | None = None,
    ) -> tuple[str, ...]:
        """Add one row per scope each root offers; return the added scope ids.

        With ``execution_root``, the single root becomes one row that executes
        on that separately prepared root.
        """

        roots = tuple(self.dataset_access.require_readable(Path(root)) for root in roots)
        offers: tuple[DatasetScopeOffer, ...]
        if execution_root is not None:
            if len(roots) != 1:
                raise ValueError("A prepared execution root needs exactly one root.")
            offers = (
                DatasetScopeOffer(
                    PreparedWorkspaceScope.scope_for(
                        roots[0],
                        self.dataset_access.require_readable(Path(execution_root)),
                    ),
                    select_by_default=True,
                ),
            )
        else:
            offers = tuple(
                offer for root in roots for offer in DatasetScopeKind.offers_for_root(root)
            )
        added = self._add_scopes(
            tuple(offer.scope for offer in offers),
            label="add datasets",
        )
        if not added:
            self.publish(StatusReported("No new datasets added (duplicates skipped)"))
            return ()
        preferred = next(
            (
                offer.scope.scope_id
                for offer in offers
                if offer.select_by_default and offer.scope.scope_id in added
            ),
            added[-1],
        )
        self.select((preferred,))
        self.publish(
            StatusReported(
                f"Added {len(added)} dataset(s): "
                + ", ".join(self.dataset_name(scope_id) for scope_id in added)
            )
        )
        return added

    def ensure_datasets(self, scope_ids: Iterable[str]) -> tuple[str, ...]:
        """Register every scope id not yet in the list; return those added."""

        added = self._add_scopes(
            tuple(DatasetScope.parse(str(scope_id)) for scope_id in scope_ids),
            label="register orchestrators",
        )
        if added:
            self.publish(StatusReported(f"Added {len(added)} dataset(s) from code"))
        return added

    def _add_scopes(
        self,
        scopes: tuple[DatasetScope, ...],
        *,
        label: str,
        source_role: type[SourceSelectionRole] | None = None,
    ) -> tuple[str, ...]:
        current = dataset_scope_ids()
        added: list[str] = []
        for scope in scopes:
            if scope.scope_id in current or scope.scope_id in added:
                continue
            self._create_orchestrator(scope, source_role=source_role)
            added.append(scope.scope_id)
        if added:
            with ObjectStateRegistry.atomic(label):
                write_dataset_scope_ids([*current, *added])
            self.refresh()
        return tuple(added)

    def _create_orchestrator(
        self,
        scope: DatasetScope,
        *,
        source_role: type[SourceSelectionRole] | None = None,
    ) -> ObjectState:
        existing = ObjectStateRegistry.get_by_scope(scope.scope_id)
        if existing is not None:
            return existing
        orchestrator = PipelineOrchestrator(
            dataset_root=scope.root,
            storage_registry=_create_storage_registry(),
            selected_pipeline_path=scope.pipeline_path,
            transport_config=self.client.config,
        )
        if source_role is not None:
            orchestrator.apply_pipeline_config(
                source_role.pipeline_config_for_source(orchestrator.pipeline_config)
            )
        state = ObjectState(
            object_instance=orchestrator,
            scope_id=scope.scope_id,
            parent_state=ObjectStateRegistry.get_by_scope(""),
        )
        ObjectStateRegistry.register(state)
        self.publish(DatasetStateChanged(scope.scope_id, OrchestratorCreated))
        return state

    def _split_dataset_scopes(self) -> None:
        """Expand persisted plain roots that a registered kind now splits into rows."""

        scope_ids = tuple(dataset_scope_ids())
        expanded: list[str] = []
        created: list[DatasetScope] = []
        for scope_id in scope_ids:
            scope = DatasetScope.parse(scope_id)
            offers = (
                DatasetScopeKind.offers_for_root(scope.root)
                if scope.scope_id == str(scope.root)
                else ()
            )
            targets = tuple(offer.scope for offer in offers) or (scope,)
            if any(target.scope_id != scope_id for target in targets):
                created.extend(targets)
            for target in targets:
                if target.scope_id not in expanded:
                    expanded.append(target.scope_id)
        if tuple(expanded) == scope_ids:
            return
        with ObjectStateRegistry.atomic("split dataset scopes"):
            for scope in created:
                self._create_orchestrator(scope)
            write_dataset_scope_ids(expanded)
        logger.info("Split dataset scopes: %s -> %s", list(scope_ids), expanded)

    def delete_datasets(self, scope_ids: Iterable[str]) -> None:
        doomed = {str(scope_id) for scope_id in scope_ids}
        active = sorted(scope_id for scope_id in doomed if self.has_active_work(scope_id))
        if active:
            raise RuntimeError(
                "Cannot delete a dataset with active initialization, compilation, "
                f"or execution: {', '.join(active)}. Other datasets remain available."
            )
        names = ", ".join(self.dataset_name(scope_id) for scope_id in sorted(doomed))
        with ObjectStateRegistry.atomic(f"delete datasets {names}"):
            remaining = [
                scope_id for scope_id in dataset_scope_ids() if scope_id not in doomed
            ]
            write_dataset_scope_ids(remaining)
            for scope_id in doomed:
                ObjectStateRegistry.unregister_scope_and_descendants(scope_id)
                self.compiled.pop(scope_id, None)
        selection = tuple(s for s in self.selected_scope_ids if s not in doomed)
        if not selection and remaining:
            selection = (remaining[0],)
        self.select(selection)
        self.refresh()

    def sync_datasets(self, scope_ids: tuple[str, ...]) -> None:
        """Make the dataset list exactly ``scope_ids``."""

        requested = tuple(dict.fromkeys(str(scope_id) for scope_id in scope_ids))
        removed = [s for s in dataset_scope_ids() if s not in set(requested)]
        if removed:
            self.delete_datasets(removed)
        self.ensure_datasets(requested)
        if self.current_scope_id not in requested:
            self.select(requested[:1])

    def reorder_dataset(self, from_index: int, to_index: int) -> None:
        scope_ids = dataset_scope_ids()
        scope_ids.insert(to_index, scope_ids.pop(from_index))
        write_dataset_scope_ids(scope_ids)
        self.publish(DatasetsChanged())

    def select(self, scope_ids: Iterable[str]) -> None:
        selection = tuple(scope_ids)
        current = selection[0] if selection else ""
        if selection == self.selected_scope_ids and current == self.current_scope_id:
            return
        self.selected_scope_ids = selection
        self.current_scope_id = current
        self.publish(SelectionChanged(selection, current))
        self.publish(AvailabilityChanged())

    def publish(self, event: SessionEvent) -> SessionEventRecord:
        return self.event_log.publish(event)

    def refresh(self) -> None:
        self.publish(DatasetsChanged())
        self.publish(AvailabilityChanged())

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

    def build(
        self,
        source: RuntimeProjectionSource,
    ) -> RuntimeProjectionBundle:
        events_by_execution = {
            execution_id: list(events)
            for execution_id, events in source.events_by_execution.items()
        }
        execution_projection = build_execution_runtime_projection(
            events_by_execution,
            running_executions=source.running_executions,
            queued_executions=source.queued_executions,
        )
        debug_projection = self._debug_builder.build(
            DebugProjectionSource(
                events_by_execution=events_by_execution,
                runtime_projection=execution_projection,
                session=source.session,
                terminal_summary=source.terminal_summary,
                snapshots=source.snapshots,
            )
        )
        return RuntimeProjectionBundle(
            execution=execution_projection,
            debug=debug_projection,
        )
