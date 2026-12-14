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
from arraypipe.session.session_debug import SessionDebug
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

logger = logging.getLogger(__name__)


class Session(SessionDebug):
    """Datasets, their pipelines and executions, and the events they emit."""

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
