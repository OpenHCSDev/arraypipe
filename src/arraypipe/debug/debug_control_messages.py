from __future__ import annotations


from dataclasses import dataclass
from typing import ClassVar

from arraypipe.debug.debug_artifacts import DebugArtifactRef, DebugSnapshot
from arraypipe.debug.debug_runtime import DebugCommandType, DebugPausedWorkerStatus
from arraypipe.debug.debug_types import (
    DebugControlResponse,
    DebugSessionRequest,
    SnapshotStoreRefSnapshotStoreBackendMixin,
)
from zmqruntime.messages import TypedWireMessage



@dataclass(frozen=True)
class DebugSnapshotReadResponse(DebugControlResponse):
    """Control-channel response carrying snapshot metadata only."""

    snapshot: DebugSnapshot


@dataclass(frozen=True)
class DebugArtifactExportRequest(
    SnapshotStoreRefSnapshotStoreBackendMixin,
    DebugSessionRequest,
    TypedWireMessage,
):
    """Control-channel request for server-side artifact export/materialization."""

    wire_type: ClassVar[str] = "arraypipe_debug_export_artifact"

    artifact_ref: DebugArtifactRef
    export_root: str

    @property
    def required_non_empty_values(self) -> tuple[tuple[str, str | None], ...]:
        return (
            ("debug_session_id", self.debug_session_id),
            ("export_root", self.export_root),
        )




@dataclass(frozen=True)
class DebugWorkerCommandRequest(DebugSessionRequest, TypedWireMessage):
    """Control-channel request for a persistent paused debug worker."""

    wire_type: ClassVar[str] = "arraypipe_debug_worker_command"

    command_type: type[DebugCommandType]


@dataclass(frozen=True)
class DebugWorkerCommandResponse(DebugControlResponse):
    """Control-channel response for a persistent debug-worker command."""

    worker: DebugPausedWorkerStatus
