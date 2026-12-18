"""Worker executor base resources and lane runner implementations."""

from __future__ import annotations

import concurrent.futures
import contextlib
import logging
import signal
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterator, List, Mapping, Sequence

from arraypipe.array_pipeline.compiled_execution import CompiledExecutionBundle
from arraypipe.context.processing_context import CompiledContext, ExecutingContext
from arraypipe.execution.cancellation import ExecutionCancelledError
from arraypipe.orchestrator.execution_result import ExecutionResult
from arraypipe.orchestrator.worker_lanes import WorkerAssignmentPlan
from arraypipe.orchestrator.worker_lanes import WorkerLaneContextMap, WorkerLaneExecutionPlan
from arraypipe.steps.abstract import AbstractStep
from collections import defaultdict



logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class WorkerExecutorResources(ABC):
    """Nominal worker execution resources for one execution mode."""

    multiprocessing_context: Any
    use_multiprocessing: bool

    @staticmethod
    def initialize_process_signals() -> None:
        """Give child termination its own process lifetime, not a parent's cleanup."""

        signal.signal(signal.SIGTERM, signal.SIG_DFL)
        signal.signal(signal.SIGINT, signal.SIG_DFL)

    @property
    def executor(self) -> concurrent.futures.Executor | None:
        return None

    def execution_context(self):
        return contextlib.nullcontext()

    def install_execution_bundle(
        self, execution_bundle: CompiledExecutionBundle
    ) -> None:
        """Install any mode-specific inherited runtime state."""

    def clear_execution_bundle(self) -> None:
        """Clear mode-specific inherited runtime state."""

    def plan_worker_lanes(
        self,
        *,
        actual_max_workers: int,
        execution_bundle: CompiledExecutionBundle,
        worker_assignments: Mapping[str, Sequence[str]],
    ) -> WorkerAssignmentPlan:
        contexts_snapshot = self.contexts_snapshot(execution_bundle)
        return compiled_context_lane_planner_plan(actual_max_workers, self.uses_fork_inherited_contexts, contexts_snapshot, worker_assignments)

    @property
    @abstractmethod
    def uses_fork_inherited_contexts(self) -> bool:
        """Whether lane planning receives fork-inherited runtime context keys."""

    @abstractmethod
    def contexts_snapshot(
        self,
        execution_bundle: CompiledExecutionBundle,
    ) -> Dict[str, CompiledContext]:
        """Return the context map consumed by lane planning for this mode."""

    def run_worker_lanes(
        self,
        *,
        pipeline_definition: List[AbstractStep],
        worker_lane_execution_plan: WorkerLaneExecutionPlan,
        parent_contexts: Mapping[str, ExecutingContext],
    ) -> Dict[str, ExecutionResult]:
        """Receive every completed batch into the execution's actual parent contexts.

        A failed merge must not prevent draining other lanes or retaining their
        completed outputs. Modes drain dispatched work before raising a failure.
        """
        execution_results: Dict[str, ExecutionResult] = {}
        lane_errors: list[Exception] = []
        try:
            for lane_results in self.iter_worker_lane_results(
                pipeline_definition=pipeline_definition,
                worker_lane_execution_plan=worker_lane_execution_plan,
            ):
                execution_results.update(lane_results)
                for result in lane_results.values():
                    try:
                        result.runtime_observation.merge_into(parent_contexts)
                    except Exception as exc:
                        lane_errors.append(exc)
        except ExecutionCancelledError:
            raise
        except Exception as exc:
            lane_errors.append(exc)
        if lane_errors:
            raise lane_errors[0]
        return execution_results

    @abstractmethod
    def iter_worker_lane_results(
        self,
        *,
        pipeline_definition: List[AbstractStep],
        worker_lane_execution_plan: WorkerLaneExecutionPlan,
    ) -> Iterator[Dict[str, ExecutionResult]]:
        """Yield completed batches, draining dispatched lanes before raising."""

    def shutdown_executor(self) -> None:
        """Shutdown owned executor resources."""

    def cancel_execution(self) -> int:
        """Cancel the executor owned by this execution."""
        executor = self.executor
        if executor is not None:
            executor.shutdown(wait=False, cancel_futures=True)
        return 0

    def map_partition_invocations(
        self, func: Callable[[object], object], requests: Sequence[object]
    ) -> tuple[object, ...]:
        """Prepare dataset-scoped partitions using this execution's existing resources."""
        return tuple(func(request) for request in requests)

    def release_parent_runtime_resources(
        self,
        execution_bundle: CompiledExecutionBundle,
    ) -> None:
        """Release resources owned by the orchestrator process for this mode."""


class ContextsSnapshotMixin(WorkerExecutorResources):
    """Shared contexts_snapshot declarations."""

    def contexts_snapshot(
        self,
        execution_bundle: CompiledExecutionBundle,
    ) -> Dict[str, CompiledContext]:
        return dict(execution_bundle.runtime_contexts)


class UsesForkInheritedContextsWorkerExecutorResources(WorkerExecutorResources):
    """Shared uses_fork_inherited_contexts override beneath WorkerExecutorResources."""

    @property
    def uses_fork_inherited_contexts(self) -> bool:
        return False






def compiled_context_lane_planner_plan(_actual_max_workers: int, _fork_inherited_execution: bool, contexts_snapshot: Mapping[str, CompiledContext], worker_assignments: Mapping[str, Sequence[str]]) -> WorkerAssignmentPlan:
    contexts_by_axis = _compiled_context_lane_planner_contexts_by_axis(contexts_snapshot)
    resolved_assignments = _compiled_context_lane_planner_resolved_assignments(_actual_max_workers, 
        contexts_by_axis,
        worker_assignments,
    )
    axis_to_worker = _compiled_context_lane_planner_axis_to_worker(resolved_assignments)
    lane_axis_contexts = _compiled_context_lane_planner_lane_axis_contexts(_fork_inherited_execution, 
        contexts_snapshot,
        contexts_by_axis,
        resolved_assignments,
        axis_to_worker,
    )
    return WorkerAssignmentPlan(
        worker_assignments=resolved_assignments,
        lane_axis_contexts=lane_axis_contexts,
    )


def _compiled_context_lane_planner_contexts_by_axis(contexts_snapshot: Mapping[str, CompiledContext]) -> Dict[str, List[str]]:
    contexts_by_axis: dict[str, list[str]] = defaultdict(list)
    for context_key, context in contexts_snapshot.items():
        contexts_by_axis[context.require_axis_id()].append(context_key)
    return dict(contexts_by_axis)


def _compiled_context_lane_planner_resolved_assignments(_actual_max_workers: int, contexts_by_axis: Mapping[str, List[str]], worker_assignments: Mapping[str, Sequence[str]]) -> Dict[str, List[str]]:
    if not worker_assignments:
        return _compiled_context_lane_planner_default_assignments(_actual_max_workers, contexts_by_axis)

    resolved_assignments = {
        worker_slot: list(owned)
        for worker_slot, owned in worker_assignments.items()
        if owned
    }
    _compiled_context_lane_planner_validate_assignments(contexts_by_axis, resolved_assignments)
    return resolved_assignments


def _compiled_context_lane_planner_default_assignments(_actual_max_workers: int, contexts_by_axis: Mapping[str, List[str]]) -> Dict[str, List[str]]:
    generated: Dict[str, List[str]] = {
        f"worker_{idx}": [] for idx in range(_actual_max_workers)
    }
    for idx, axis_id in enumerate(sorted(contexts_by_axis.keys())):
        generated[f"worker_{idx % _actual_max_workers}"].append(axis_id)

    resolved_assignments = {
        worker_slot: owned for worker_slot, owned in generated.items() if owned
    }
    _compiled_context_lane_planner_validate_assignments(contexts_by_axis, resolved_assignments)
    return resolved_assignments


def _compiled_context_lane_planner_validate_assignments(contexts_by_axis: Mapping[str, List[str]], worker_assignments: Mapping[str, List[str]]) -> None:
    expected_axis_ids = set(contexts_by_axis.keys())
    all_assigned_axis_ids: list[str] = []
    for owned in worker_assignments.values():
        all_assigned_axis_ids.extend(owned)

    if len(all_assigned_axis_ids) != len(set(all_assigned_axis_ids)):
        raise RuntimeError(
            f"Duplicate axis ownership detected in worker_assignments: {dict(worker_assignments)}"
        )
    if set(all_assigned_axis_ids) != expected_axis_ids:
        raise RuntimeError(
            f"worker_assignments mismatch. expected={sorted(expected_axis_ids)}, got={sorted(all_assigned_axis_ids)}"
        )


def _compiled_context_lane_planner_axis_to_worker(worker_assignments: Mapping[str, List[str]]) -> Dict[str, str]:
    axis_to_worker: Dict[str, str] = {}
    for worker_slot, owned in worker_assignments.items():
        for axis_id in owned:
            axis_to_worker[axis_id] = worker_slot
    return axis_to_worker


def _compiled_context_lane_planner_lane_axis_contexts(_fork_inherited_execution: bool, contexts_snapshot: Mapping[str, CompiledContext], contexts_by_axis: Mapping[str, List[str]], worker_assignments: Mapping[str, List[str]], axis_to_worker: Mapping[str, str]) -> WorkerLaneContextMap:
    lane_axis_contexts: WorkerLaneContextMap = {
        worker_slot: [] for worker_slot in worker_assignments.keys()
    }

    for axis_id, axis_context_keys in contexts_by_axis.items():
        worker_slot = axis_to_worker[axis_id]
        if _fork_inherited_execution:
            lane_axis_contexts[worker_slot].append(
                (axis_id, list(axis_context_keys))
            )
        else:
            lane_axis_contexts[worker_slot].append(
                (
                    axis_id,
                    [
                        (context_key, contexts_snapshot[context_key])
                        for context_key in axis_context_keys
                    ],
                )
            )
    return lane_axis_contexts
