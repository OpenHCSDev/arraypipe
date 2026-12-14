"""Debug executions: compile reuse, submission, worker commands and export."""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import TypeVar

from arraypipe.debug.debug_artifacts import DebugArtifactRef
from arraypipe.debug.debug_runtime import (
    DebugCommandType,
    DebugExecutionConfig,
    DebugPausedWorkerStatus,
    DebugReplayMode,
    WarmArtifactReplay,
)
from arraypipe.debug.debug_snapshot_stores import DebugTerminalSummary
from arraypipe.debug.debug_types import DebugArtifactExportResponse
from arraypipe.execution.session_events import ExecutionStateChanged, StatusReported
from arraypipe.runtime.zmq.zmq_execution_client import ZMQExecutionClient
from arraypipe.runtime.zmq.zmq_execution_submission import ZMQExecutionRequestBuilder
from arraypipe.session.compilation import DatasetPipelineRequest, run_blocking
from arraypipe.session.session_state import SessionState
from python_introspect import project_dataclass


logger = logging.getLogger(__name__)
DebugClientResultT = TypeVar("DebugClientResultT")


@dataclass(frozen=True, kw_only=True)
class DebugRunRequest(DebugExecutionConfig):
    """Debug execution identity threaded through compile and run submission."""

    snapshot_store_ref: str
    command_type: type[DebugCommandType]
    pause_step_indices: tuple[int, ...]
    selected_source_group: str | None
    replay_mode: type[DebugReplayMode] = WarmArtifactReplay

    @property
    def execution_config(self) -> DebugExecutionConfig:
        return project_dataclass(DebugExecutionConfig, self)

    @property
    def compile_config_params(self) -> dict:
        return self.execution_config.compile_cache_config_params()


class DebugRuns(SessionState):
    """Owns debug compile reuse, debug submission, worker controls and export."""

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
