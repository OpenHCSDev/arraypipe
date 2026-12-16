"""Worker-lane identity and assignment planning for compiled executions."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Mapping, Sequence, TypeAlias

from arraypipe.context.processing_context import CompiledContext
from arraypipe.debug.debug_execution_policies import DebugExecutionPolicy
from arraypipe.debug.debug_step_stop_strategies import DebugSinkInstallRequest
from arraypipe.orchestrator.execution_result import RuntimeObservationMode
from arraypipe.progress.types import ProgressExecutionContext
from python_introspect import project_dataclass


TransportAxisContexts: TypeAlias = List[tuple[str, CompiledContext]]
ForkAxisContextKeys: TypeAlias = List[str]
LaneAxisContextPayload: TypeAlias = TransportAxisContexts | ForkAxisContextKeys
WorkerLaneAxisContexts: TypeAlias = List[tuple[str, LaneAxisContextPayload]]
WorkerLaneContextMap: TypeAlias = Dict[str, WorkerLaneAxisContexts]


class ForkInheritedWorkerExecutionState:
    """Compiled execution state inherited by forked worker processes."""

    _current: CompiledExecutionBundle | None = None

    @classmethod
    def install(cls, execution_bundle: CompiledExecutionBundle) -> None:
        cls._current = execution_bundle

    @classmethod
    def clear(cls) -> None:
        cls._current = None

    @classmethod
    def require_current(cls) -> CompiledExecutionBundle:
        if cls._current is None:
            raise RuntimeError(
                "ForkInheritedWorkerExecutionState is not installed in this worker."
            )
        return cls._current

    @classmethod
    def resolve_lane_contexts(
        cls,
        lane_axis_context_keys: List[tuple[str, List[str]]],
    ) -> List[tuple[str, TransportAxisContexts]]:
        contexts = cls.require_current().runtime_contexts
        return [
            (
                axis_id,
                [(context_key, contexts[context_key]) for context_key in context_keys],
            )
            for axis_id, context_keys in lane_axis_context_keys
        ]


@dataclass(frozen=True)
class WorkerLaneExecutionContext(ProgressExecutionContext):
    """One worker lane of an execution: its slot and the partition values it owns."""

    debug_execution_policy: DebugExecutionPolicy
    worker_slot: str
    worker_assignments: Mapping[str, Sequence[str]]

    @property
    def owned_partition_values(self) -> tuple[str, ...]:
        return tuple(self.worker_assignments[self.worker_slot])

    @property
    def execution_axis_values(self) -> tuple[str, ...]:
        """Complete execution domain, independent of this worker's partition."""
        return tuple(
            value for values in self.worker_assignments.values() for value in values
        )

    def event_fields(self) -> dict[str, object]:
        """Every event a lane emits carries the lane's claim."""

        return {
            **ProgressExecutionContext.event_fields(self),
            "worker_slot": self.worker_slot,
            "owned_partition_values": list(self.owned_partition_values),
        }

    def install_debug_sink(self, processing_context: DebugExecutionContext) -> None:
        self.debug_execution_policy.install_context_sink(
            DebugSinkInstallRequest(context=processing_context, progress_context=self)
        )


@dataclass(frozen=True)
class WorkerAssignmentPlan:
    """Validated axis ownership and lane context projection for workers."""

    worker_assignments: Dict[str, List[str]]
    lane_axis_contexts: WorkerLaneContextMap

    def active_lane_items(self) -> tuple[tuple[str, WorkerLaneAxisContexts], ...]:
        """Return worker lanes that own at least one axis context."""

        return tuple(
            (worker_slot, lane_contexts)
            for worker_slot, lane_contexts in self.lane_axis_contexts.items()
            if lane_contexts
        )


@dataclass(frozen=True, kw_only=True)
class ExecutionPolicyFields:
    """Debug and runtime-observation policies shared by bundle and lane plans."""

    debug_execution_policy: DebugExecutionPolicy
    runtime_observation_mode: type[RuntimeObservationMode]


@dataclass(frozen=True)
class WorkerLaneExecutionPlan(ProgressExecutionContext, ExecutionPolicyFields):
    """Shared execution plan for deterministic worker-lane runners."""

    assignments: WorkerAssignmentPlan

    def active_lane_items(self) -> tuple[tuple[str, WorkerLaneAxisContexts], ...]:
        """Return worker lanes that own at least one axis context."""

        return self.assignments.active_lane_items()

    def lane_context(self, worker_slot: str) -> WorkerLaneExecutionContext:
        """The lane's context: this plan's identity plus the lane's slot."""

        return project_dataclass(
            WorkerLaneExecutionContext,
            self,
            worker_slot=worker_slot,
            worker_assignments=self.assignments.worker_assignments,
        )


