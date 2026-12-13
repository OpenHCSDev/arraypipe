from __future__ import annotations

import dataclasses
from abc import abstractmethod
from dataclasses import dataclass
from typing import ClassVar

from arraypipe.debug.debug_runtime import (
    DebugCommandStrategy,
    DebugCommandType,
    DebugExecutionConfig,
    DebugExecutionContext,
    RunToPauseDebugCommand,
    StepDebugCommand,
)
from arraypipe.progress.types import ProgressExecutionContext


class DebugStepStopStrategy(DebugCommandStrategy):
    """Command-specific policy for stopping bounded debug execution after a step."""

    __registry__: ClassVar[
        dict[type[DebugCommandType], type[DebugStepStopStrategy]]
    ] = {}

    @classmethod
    def for_config(
        cls,
        config: DebugExecutionConfig,
    ) -> DebugStepStopStrategy:
        strategy_type = cls.__registry__.get(
            config.command_type,
            NeverStopDebugStepStrategy,
        )
        return strategy_type(config)

    @abstractmethod
    def should_stop_after_step(
        self,
        *,
        step_index: int,
        step_name: str,
    ) -> bool:
        """Return whether execution should stop after this completed step."""


class NeverStopDebugStepStrategy(DebugStepStopStrategy):
    """Default command strategy for unbounded debug run commands."""

    def should_stop_after_step(
        self,
        *,
        step_index: int,
        step_name: str,
    ) -> bool:
        del step_index, step_name
        return False


class StepDebugStepStopStrategy(DebugStepStopStrategy):
    """Stop after one completed step."""

    command_type = StepDebugCommand

    def should_stop_after_step(
        self,
        *,
        step_index: int,
        step_name: str,
    ) -> bool:
        del step_name
        if self.config is None:
            raise RuntimeError("Step debug strategy requires a config.")
        return step_index == self.config.start_step_index


class RunToPauseDebugStepStopStrategy(DebugStepStopStrategy):
    """Stop when a completed step is marked as a debug pause boundary."""

    command_type = RunToPauseDebugCommand

    def should_stop_after_step(
        self,
        *,
        step_index: int,
        step_name: str,
    ) -> bool:
        del step_name
        if self.config is None:
            raise RuntimeError("Run-to-pause debug strategy requires a config.")
        return step_index in self.config.pause_step_indices


@dataclass(frozen=True)
class DebugSinkInstallRequest:
    """Execution identity needed to install one worker debug sink."""

    context: DebugExecutionContext
    progress_context: ProgressExecutionContext

    def __post_init__(self) -> None:
        for field_name, value in tuple((field.name, getattr(self.progress_context, field.name)) for field in dataclasses.fields(ProgressExecutionContext)):
            if not value:
                raise ValueError(f"{field_name} cannot be empty.")
