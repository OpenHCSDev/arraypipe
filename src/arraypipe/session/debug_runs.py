"""Debug executions: compile reuse, submission, worker commands and export."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import TypeVar

from arraypipe.debug.debug_runtime import (
    DebugCommandType,
    DebugExecutionConfig,
    DebugReplayMode,
    WarmArtifactReplay,
)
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


