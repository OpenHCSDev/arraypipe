"""Compiler-owned execution artifacts for worker transport."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Mapping, Sequence

from arraypipe.array_callable.function_step_transport import FunctionStepTransportAuthority
from arraypipe.config.pipeline_config import (
    GlobalPipelineConfig,
    MultiprocessingStartMethod,
)
from arraypipe.context.processing_context import CompiledContext
from arraypipe.steps.abstract import AbstractStep
from objectstate.lazy_factory import (
    resolve_lazy_configurations_for_serialization,
)
import multiprocessing
import sys


@dataclass(frozen=True, kw_only=True)
class WorkerStartDecisionFields:
    """Shared requested/resolved start-method policy decision."""

    requested: MultiprocessingStartMethod
    resolved: MultiprocessingStartMethod
    reason: str

    @property
    def changed(self) -> bool:
        return self.requested is not self.resolved


@dataclass(frozen=True, kw_only=True)
class CompiledWorkerStartPlan(WorkerStartDecisionFields):
    """Compiled multiprocessing start method decision."""

    gpu_enabled: bool
    server_mode: bool

    @classmethod
    def from_requested(
        cls,
        requested: MultiprocessingStartMethod,
        *,
        server_mode: bool,
        execution_facts: WorkerStartExecutionFacts,
    ) -> CompiledWorkerStartPlan:
        decision = resolve_worker_start_context(
            requested,
            server_mode=server_mode,
            gpu_enabled=execution_facts.gpu_enabled,
        )
        return cls(
            requested=decision.requested,
            resolved=decision.resolved,
            reason=decision.reason,
            gpu_enabled=execution_facts.gpu_enabled,
            server_mode=server_mode,
        )

    def multiprocessing_context(self):
        import multiprocessing

        return multiprocessing.get_context(self.resolved.value)


@dataclass(frozen=True)
class CompiledRuntimeEnvironmentPlan:
    """Compiled runtime environment facts consumed by worker execution."""

    worker_start: CompiledWorkerStartPlan
    use_threading: bool
    configured_num_workers: int

    @classmethod
    def from_global_config(
        cls,
        global_config: GlobalPipelineConfig,
        *,
        compiled_contexts: Mapping[str, CompiledContext] | None,
        server_mode: bool,
    ) -> CompiledRuntimeEnvironmentPlan:
        execution_facts = WorkerStartExecutionFacts.from_compiled_contexts(
            compiled_contexts
        )
        return cls(
            worker_start=CompiledWorkerStartPlan.from_requested(
                global_config.multiprocessing_start_method,
                server_mode=server_mode,
                execution_facts=execution_facts,
            ),
            use_threading=global_config.use_threading,
            configured_num_workers=global_config.num_workers,
        )

    @property
    def multiprocessing_start_method(self) -> MultiprocessingStartMethod:
        return self.worker_start.resolved

    def with_execution_shape(
        self,
        *,
        use_threading: bool,
        configured_num_workers: int,
    ) -> CompiledRuntimeEnvironmentPlan:
        """Return this compiled plan with worker-shape scalars replaced."""

        return replace(
            self,
            use_threading=use_threading,
            configured_num_workers=configured_num_workers,
        )


@dataclass(frozen=True)
class CompiledExecutionBundle:
    """Compiled execution data split by semantic role.

    ``runtime_contexts`` preserve the rich in-process compiled state used for
    runtime facts and fork inheritance. ``transport_contexts`` are the
    pickle-safe plan snapshots derived at bundle construction and submitted
    through worker queues. Runtime services and author configuration objects
    retain their existing shared lifetimes; later runtime plan replacement does
    not update this transport snapshot.
    """

    pipeline_definition: Sequence[AbstractStep]
    runtime_contexts: Mapping[str, CompiledContext]
    transport_contexts: Mapping[str, CompiledContext]
    worker_assignments: Mapping[str, list[str]]
    runtime_environment: CompiledRuntimeEnvironmentPlan

    @property
    def axis_ids(self) -> tuple[str, ...]:
        """Return the context-owned multiprocessing-axis identities."""

        return self.context_axis_ids(self.runtime_contexts)

    @staticmethod
    def context_axis_ids(
        runtime_contexts: Mapping[str, CompiledContext],
    ) -> tuple[str, ...]:
        """Return the distinct partition identities declared by the contexts."""
        return tuple(
            sorted(
                {
                    context.require_axis_id()
                    for context in runtime_contexts.values()
                }
            )
        )

    @property
    def requires_parent_runtime_observation(self) -> bool:
        """Return whether compiled scopes require worker records in the parent."""

        return any(
            plan.execution_scope.requires_parent_runtime_observation
            for context in self.runtime_contexts.values()
            for plan in context.step_plans.values()
        )

    @classmethod
    def from_runtime_contexts(
        cls,
        *,
        pipeline_definition: Sequence[AbstractStep],
        runtime_contexts: Mapping[str, CompiledContext],
        worker_assignments: Mapping[str, list[str]],
        runtime_environment: CompiledRuntimeEnvironmentPlan,
    ) -> CompiledExecutionBundle:
        transport_contexts = FunctionStepTransportAuthority.normalize_contexts(
            resolve_lazy_configurations_for_serialization(dict(runtime_contexts.items()))
        )
        return cls(
            pipeline_definition=pipeline_definition,
            runtime_contexts=dict(runtime_contexts.items()),
            transport_contexts=transport_contexts,
            worker_assignments={
                key: list(value) for key, value in worker_assignments.items()
            },
            runtime_environment=runtime_environment,
        )

    @classmethod
    def from_unassigned_runtime_contexts(
        cls,
        *,
        pipeline_definition: Sequence[AbstractStep],
        runtime_contexts: Mapping[str, CompiledContext],
        runtime_environment: CompiledRuntimeEnvironmentPlan,
    ) -> CompiledExecutionBundle:
        """Create a bundle before worker ownership has been assigned."""

        return cls.from_runtime_contexts(
            pipeline_definition=pipeline_definition,
            runtime_contexts=runtime_contexts,
            worker_assignments={},
            runtime_environment=runtime_environment,
        )

    def for_transport_serialization(
        self,
        *,
        context_keys: Sequence[str] | None = None,
    ) -> CompiledExecutionBundle:
        """Derive pickle-safe contexts while retaining shared declarations."""
        contexts = (
            self.transport_contexts
            if context_keys is None
            else {key: self.transport_contexts[key] for key in context_keys}
        )
        return replace(
            self,
            pipeline_definition=FunctionStepTransportAuthority.normalize_pipeline(
                list(self.pipeline_definition)
            ),
            runtime_contexts=contexts,
            transport_contexts=contexts,
        )


@dataclass(frozen=True)
class WorkerStartExecutionFacts:
    """Compiled execution facts that constrain worker start policy."""

    gpu_enabled: bool = False

    @classmethod
    def from_compiled_contexts(
        cls,
        compiled_contexts: Mapping[str, CompiledContext] | None,
    ) -> WorkerStartExecutionFacts:
        if not compiled_contexts:
            return cls()

        for context in compiled_contexts.values():
            for step_plan in context.step_plans.values():
                if step_plan.requires_gpu:
                    return cls(gpu_enabled=True)
        return cls()


@dataclass(frozen=True)
class WorkerStartPlatform:
    """Platform capabilities relevant to multiprocessing start selection."""

    name: str

    @classmethod
    def current(cls) -> WorkerStartPlatform:
        return cls(name=sys.platform)

    @property
    def is_windows(self) -> bool:
        return self.name.startswith("win")

    @property
    def is_macos(self) -> bool:
        return self.name == "darwin"

    @property
    def is_linux(self) -> bool:
        return self.name.startswith("linux")


@dataclass(frozen=True)
class WorkerStartDecision(WorkerStartDecisionFields):
    """Resolved multiprocessing context plus the policy reason."""

    context: multiprocessing.context.BaseContext


def resolve_worker_start_context(
    requested: MultiprocessingStartMethod,
    *,
    server_mode: bool,
    gpu_enabled: bool,
    allow_unsafe_fork: bool = False,
    platform: WorkerStartPlatform | None = None,
) -> WorkerStartDecision:
    """Resolve the worker start method for one execution.

    The resolver owns worker-start safety policy so execution entry points do not
    hardcode their own spawn/fork branches. The returned context should be used
    for every multiprocessing primitive created for the same execution.
    """

    platform = platform or WorkerStartPlatform.current()

    if platform.is_windows:
        if not requested.uses_spawn:
            raise ValueError(
                f"Windows only supports {MultiprocessingStartMethod.SPAWN.value!r} "
                f"worker start, got {requested.value!r}."
            )
        return _decision(requested, requested, "windows requires spawn")

    if requested.uses_spawn:
        return _decision(requested, requested, "spawn requested")

    if platform.is_macos and not allow_unsafe_fork:
        return _decision(
            requested,
            MultiprocessingStartMethod.SPAWN,
            "macOS fork-style workers require explicit unsafe override",
        )

    if gpu_enabled and not allow_unsafe_fork:
        return _decision(
            requested,
            MultiprocessingStartMethod.SPAWN,
            "GPU execution requires spawn unless unsafe fork is explicitly allowed",
        )

    if platform.is_linux:
        return _decision(
            requested,
            requested,
            (
                "linux CPU/server execution honors configured worker start method"
                if server_mode
                else "linux CPU execution honors configured worker start method"
            ),
        )

    if allow_unsafe_fork:
        return _decision(
            requested,
            requested,
            "unsafe fork override honors configured worker start method",
        )

    return _decision(
        requested,
        MultiprocessingStartMethod.SPAWN,
        f"unknown platform {platform.name!r} falls back to spawn",
    )


def _decision(
    requested: MultiprocessingStartMethod,
    resolved: MultiprocessingStartMethod,
    reason: str,
) -> WorkerStartDecision:
    return WorkerStartDecision(
        requested=requested,
        resolved=resolved,
        reason=reason,
        context=multiprocessing.get_context(resolved.value),
    )
