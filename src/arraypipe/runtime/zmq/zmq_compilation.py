"""Compilation and compile-artifact reuse for ZMQ execution."""

from __future__ import annotations

import logging
import time
from abc import ABC, abstractmethod
from collections.abc import Callable, MutableMapping
from dataclasses import dataclass, field
from typing import Any, Mapping

from arraypipe.config.pipeline_config import GlobalPipelineConfig
from arraypipe.context.processing_context import ProcessingContext
from arraypipe.array_pipeline.compiled_execution import CompiledExecutionBundle
from arraypipe.execution.execution_state import ExecutionOutputSummary
from arraypipe.orchestrator.orchestrator import PipelineOrchestrator
from arraypipe.orchestrator.compiled_invocation import CompiledBundleInvocation, CompiledInvocation
from arraypipe.progress.types import ExecutionSubjectIdentityMixin, progress_queue_scope
from arraypipe.runtime.zmq.zmq_execution_signature import ExecutionConfigBundle
from arraypipe.runtime.zmq.zmq_progress import (
    ZMQCompileProgressHeartbeat,
    ZMQProgressEmitter,
)
from arraypipe.steps.abstract import AbstractStep


@dataclass(frozen=True, kw_only=True)
class PipelineCompilation(ABC):
    orchestrator: PipelineOrchestrator

    @abstractmethod
    def compile_bundle(self) -> CompiledExecutionBundle:
        """Compile this operation's actual source and controls through the kernel."""


logger = logging.getLogger(__name__)


def extract_compiled_step_names(
    compiled_contexts: Mapping[str, ProcessingContext],
) -> list[str]:
    """Extract ordered step names from compiled step plans."""

    if not compiled_contexts:
        raise ValueError("Compile artifact missing compiled_contexts")

    ordered_names: list[str] | None = None
    for context_key, context in compiled_contexts.items():
        step_names = [
            plan.step_name for _step_index, plan in sorted(context.step_plans.items())
        ]
        if ordered_names is None:
            ordered_names = step_names
            continue
        if step_names != ordered_names:
            raise ValueError(
                "Compiled contexts disagree on step names: "
                f"{context_key} has {step_names}, expected {ordered_names}"
            )

    return [] if ordered_names is None else ordered_names


@dataclass(frozen=True, slots=True)
class ZMQCompilationResult:
    """Compiled execution artifacts needed by worker execution."""

    invocation: CompiledInvocation
    output_dataset: ExecutionOutputSummary = ExecutionOutputSummary()

    @property
    def execution_bundle(self) -> CompiledExecutionBundle:
        return self.invocation.execution_bundle

    @property
    def compiled_axis_ids(self) -> list[str]:
        return list(self.execution_bundle.axis_ids)

    @property
    def step_names(self) -> list[str]:
        return extract_compiled_step_names(self.execution_bundle.runtime_contexts)

    @property
    def worker_assignments(self) -> dict[str, list[str]]:
        return {
            worker_slot: list(axis_ids)
            for worker_slot, axis_ids in self.execution_bundle.worker_assignments.items()
        }


@dataclass(frozen=True, kw_only=True)
class ExecutionIdSubjectIdMixin(ExecutionSubjectIdentityMixin):
    """Shared execution_id, subject_id, compilation_signature declarations."""

    __slots__ = ()

    compilation_signature: str
    debug_replay_signature: str


def _compile_default_bundle_invocation(
    compilation: ZMQCompilationRequest,
) -> CompiledInvocation:
    return CompiledBundleInvocation(compilation.compile_bundle())


@dataclass(frozen=True, slots=True, kw_only=True)
class ZMQCompilationRequest(ExecutionIdSubjectIdMixin, PipelineCompilation):
    """Compile or reuse a compile artifact for one ZMQ execution."""

    pipeline_steps: list[AbstractStep]
    resolved_config: GlobalPipelineConfig | None
    partition_values: list[str]
    compile_artifact_id: str | None
    retain_compile_artifact: bool
    compiled_artifacts: MutableMapping[str, ZMQCompileArtifactRecord]
    progress_emitter: ZMQProgressEmitter
    compiler_progress_queue: Any
    debug_execution_policy: Any
    compile_heartbeat_interval_seconds: float = 2.0
    invocation_compiler: Callable[[ZMQCompilationRequest], CompiledInvocation] = _compile_default_bundle_invocation

    def resolve(self) -> ZMQCompilationResult:
        if self.compile_artifact_id is not None:
            return self.reuse_artifact()
        return self.compile_fresh()

    def reuse_artifact(self) -> ZMQCompilationResult:
        artifact_id = self.compile_artifact_id or ""
        if artifact_id not in self.compiled_artifacts:
            raise ValueError(
                f"Missing compile artifact '{self.compile_artifact_id}'. "
                "Re-run compilation before execution."
            )
        artifact = self.compiled_artifacts[artifact_id]
        expected_signature = (
            self.debug_replay_signature
            if self.retain_compile_artifact
            else self.compilation_signature
        )
        artifact.require_compatible_request(
            subject_id=self.subject_id,
            signature=expected_signature,
            retain_compile_artifact=self.retain_compile_artifact,
        )

        compilation = artifact.compilation
        step_names = compilation.step_names
        if not self.retain_compile_artifact:
            self.compiled_artifacts.pop(self.compile_artifact_id)
        self.progress_emitter.artifact_init_started(
            compiled_axis_ids=compilation.compiled_axis_ids,
            worker_assignments=compilation.worker_assignments,
            step_names=step_names,
        )
        logger.info(
            "[%s] Reused compile artifact %s for subject %s (sig=%s)",
            self.execution_id,
            self.compile_artifact_id,
            self.subject_id,
            expected_signature[:12],
        )
        return compilation

    def compile_bundle(self) -> CompiledExecutionBundle:
        return self.orchestrator.compile_pipelines(
            pipeline_definition=self.pipeline_steps,
            partition_values=self.partition_values,
            is_zmq_execution=True,
            debug_execution_policy=self.debug_execution_policy,
            resolved_config=self.resolved_config,
        )

    def compile_invocation(self) -> CompiledInvocation:
        return self.invocation_compiler(self)

    def compile_fresh(self) -> ZMQCompilationResult:

        if self.resolved_config is None:
            raise ValueError("Fresh compilation requires resolved configuration.")

        with (
            progress_queue_scope(self.compiler_progress_queue),
            ZMQCompileProgressHeartbeat(
                progress_emitter=self.progress_emitter,
                step_count=len(self.pipeline_steps),
                interval_seconds=self.compile_heartbeat_interval_seconds,
            ),
        ):
            invocation = self.compile_invocation()

        execution_bundle = invocation.execution_bundle
        compiled_contexts = execution_bundle.runtime_contexts
        if not compiled_contexts:
            raise ValueError("Compilation produced no compiled contexts")

        output_dataset_root = next(iter(compiled_contexts.values())).output_dataset_root
        compilation = ZMQCompilationResult(
            invocation=invocation,
            output_dataset=ExecutionOutputSummary(
                output_dataset_root=(
                    None if output_dataset_root is None else str(output_dataset_root)
                ),
                auto_add_output_dataset=bool(self.resolved_config.auto_add_output_dataset),
            ),
        )
        self.progress_emitter.compiled_init_started(
            compiled_axis_ids=compilation.compiled_axis_ids,
            worker_assignments=compilation.worker_assignments,
        )
        self.progress_emitter.compile_succeeded(
            step_count=len(compilation.step_names),
            compiled_axis_ids=compilation.compiled_axis_ids,
            worker_assignments=compilation.worker_assignments,
        )
        for axis_id in compilation.compiled_axis_ids:
            self.progress_emitter.axis_compile_succeeded(axis_id)
        logger.info(
            "[%s] Captured output summary %s",
            self.execution_id,
            compilation.output_dataset,
        )
        return compilation


@dataclass(frozen=True, slots=True, kw_only=True)
class ZMQCompileArtifactRecord(ExecutionIdSubjectIdMixin):
    """Stored compile-only artifact payload."""

    compilation: ZMQCompilationResult
    configs: ExecutionConfigBundle
    created_at: float = field(default_factory=time.time)

    def signature_for_retain_policy(self, retain_compile_artifact: bool) -> str:
        if retain_compile_artifact:
            return self.debug_replay_signature
        return self.compilation_signature

    def require_compatible_request(
        self,
        *,
        subject_id: str,
        signature: str,
        retain_compile_artifact: bool,
    ) -> None:
        """Admit the exact compiled declaration before evaluating or preparing work."""
        if self.signature_for_retain_policy(retain_compile_artifact) != signature:
            raise ValueError(
                f"Compile artifact '{self.execution_id}' does not match execution request"
            )
        if self.subject_id != str(subject_id):
            raise ValueError(
                f"Compile artifact '{self.execution_id}' is for subject "
                f"{self.subject_id}, not {subject_id}"
            )
