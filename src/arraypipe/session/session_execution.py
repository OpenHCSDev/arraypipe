"""Dataset initialization, server connection, and batch execution lifecycle."""

from __future__ import annotations

import asyncio
from functools import partial
import logging
import threading
from collections.abc import Callable
from pathlib import Path

from arraypipe.config.pipeline_config import GlobalPipelineConfig
from arraypipe.dataset_sources.dataset_roots import DatasetRootRule
from arraypipe.dataset_sources.dataset_scopes import DatasetScope
from arraypipe.dataset_sources.source import PreparedWorkspaceSource
from arraypipe.execution.execution_state import ExecutionCompletionPayload
from arraypipe.execution.input_workspace import (
    InputWorkspacePreparationResult,
    derived_workspace_root,
    mirror_input_workspace,
)
from arraypipe.execution.manager_execution_state import ManagerExecutionState
from arraypipe.execution.orchestrator_states import (
    OrchestratorExecuting,
    OrchestratorInitFailed,
    OrchestratorReady,
)
from arraypipe.execution.session_events import (
    BatchFinished,
    DatasetExecutionFinished,
    DatasetsChanged,
    ErrorReported,
    InitializationFailed,
    LogsCleared,
    ProgressAdvanced,
    ProgressFinished,
    ProgressStarted,
    RunTimedOut,
    SelectionChanged,
    StatusReported,
)
from arraypipe.runtime.observation_export_scope import ZMQRuntimeObservationExportScope
from arraypipe.runtime.zmq.zmq_auxiliary_params import ZMQAuxiliaryExecutionParams
from arraypipe.runtime.zmq.zmq_execution_client import ZMQExecutionClient
from arraypipe.runtime.zmq.zmq_execution_submission import ZMQExecutionRequestBuilder
from arraypipe.session.compile_batch import CompileBatch
from arraypipe.session.debug_runs import DebugRuns
from arraypipe.session.execution_control import ExecutionControl
from arraypipe.session.run_requests import dataset_pipeline_request
from arraypipe.session.session_pipelines import SessionPipelines
from arraypipe.session.session_policies import FinishedExecution
from arraypipe.session.submission import ExecutionSubmission
from objectstate import set_global_config
from objectstate.object_state import ObjectStateRegistry
from zmqruntime.messages import ExecutionRecord


logger = logging.getLogger(__name__)


class SessionExecution(
    SessionPipelines,
    CompileBatch,
    ExecutionSubmission,
    ExecutionControl,
    DebugRuns,
):
    """Owns client connection, dataset initialization, and execution batches."""

    # -- execution server -----------------------------------------------------

    async def connect_client(self) -> ZMQExecutionClient:
        return await self.client.connect(
            progress_callback=self.on_progress,
            persistent=self.client.config.persistent,
        )

    async def ensure_server(self) -> bool:
        await self.connect_client()
        return True

    async def attach_existing_server(self) -> bool:
        client = await self.client.connect_existing(
            progress_callback=self.on_progress,
            persistent=self.client.config.persistent,
            timeout=self.client.config.server_info_timeout_ms / 1000,
        )
        return client is not None

    # -- initialize -----------------------------------------------------------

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
            if orchestrator.state.skips_initialization:
                self.init_pending.discard(scope_id)
                workspace = orchestrator.input_workspace_preparation_result
                if workspace is not None:
                    self.main_thread.call(
                        partial(self.import_workspace_pipeline, scope_id, workspace)
                    )
            else:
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

    # -- run ------------------------------------------------------------------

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
