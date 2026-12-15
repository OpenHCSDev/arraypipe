"""The compiler operation shared by local and transported invocations."""

from abc import ABC, abstractmethod
from dataclasses import dataclass

from arraypipe.array_pipeline.compiled_execution import CompiledExecutionBundle
from arraypipe.orchestrator.orchestrator import PipelineOrchestrator


@dataclass(frozen=True, kw_only=True)
class PipelineCompilation(ABC):
    orchestrator: PipelineOrchestrator

    @abstractmethod
    def compile_bundle(self) -> CompiledExecutionBundle:
        """Compile this operation's actual source and controls through the kernel."""
