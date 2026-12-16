from __future__ import annotations

import concurrent.futures
import contextlib
import logging
import pickle
from dataclasses import dataclass, field
from multiprocessing.connection import wait as wait_for_worker_connections
from typing import Any, Callable, Dict, Iterable, List, Mapping, Sequence, cast

from arraypipe.array_pipeline.compiled_execution import CompiledExecutionBundle
from arraypipe.steps.abstract import AbstractStep
from arraypipe.context.processing_context import ExecutingContext
from arraypipe.execution.cancellation import ExecutionCancellationSignal
from arraypipe.orchestrator.execution_result import ExecutionResult
from arraypipe.orchestrator.fork_worker_lane_runners import (
    ForkInheritedWorkerLaneRunner,
    PreparedForkWorkerLaneRunner,
)
from arraypipe.orchestrator.worker_commands import (
    FinishExecution,
    MapPartitions,
    WorkerProcess,
)
from arraypipe.orchestrator.worker_lane_axis_execution import _release_runtime_resources
from arraypipe.orchestrator.worker_lane_execution import ExecuteShippedLane
from arraypipe.orchestrator.worker_lane_runners import ContextsSnapshotMixin, UsesForkInheritedContextsWorkerExecutorResources
from arraypipe.orchestrator.worker_lanes import (
    ForkInheritedWorkerExecutionState,
    WorkerLaneExecutionContext,
    WorkerLaneExecutionPlan,
)
from arraypipe.orchestrator.worker_lane_execution import execute_worker_lane
from arraypipe.progress.types import (
    AxisErrorProgressPhase,
    ErrorProgressStatus,
    ProgressQueue,
)
from arraypipe.array_callable.function_step_transport import FunctionStepTransportAuthority
from arraypipe.orchestrator.worker_lane_axis_execution import PIPELINE_PROGRESS_STEP_NAME



logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class InlineWorkerExecutorResources(
    ContextsSnapshotMixin,
    UsesForkInheritedContextsWorkerExecutorResources,
):
    """In-process single-lane execution resources."""

    cancellation: ExecutionCancellationSignal

    def run_worker_lanes(
        self,
        *,
        pipeline_definition: List[AbstractStep],
        worker_lane_execution_plan: WorkerLaneExecutionPlan,
        parent_contexts: Mapping[str, ExecutingContext],
    ) -> Dict[str, ExecutionResult]:
        lane_results = inline_worker_lane_runner_run(self.cancellation, 
            pipeline_definition,
            worker_lane_execution_plan,
        )
        for result in lane_results.values():
            result.runtime_observation.merge_into(parent_contexts)
        return lane_results


@dataclass(frozen=True)
class ForkInheritedWorkerExecutorResources(ContextsSnapshotMixin):
    """Fork-inherited runtime context execution resources."""

    _runner: ForkInheritedWorkerLaneRunner = field(repr=False, compare=False)

    @contextlib.contextmanager
    def execution_context(self):
        try:
            yield
        except BaseException:
            try:
                self.shutdown_executor()
            except Exception:
                logger.exception(
                    "Fork worker shutdown failed while handling execution failure"
                )
            raise
        else:
            self.shutdown_executor()

    def shutdown_executor(self) -> None:
        self._runner.shutdown()

    def cancel_execution(self) -> int:
        return self._runner.cancel()

    @property
    def worker_processes(self) -> list[WorkerProcess]:
        """The worker processes this execution may hand partition work to."""

        return self._runner.workers

    def collect_results(self, workers: Sequence[WorkerProcess]) -> Iterable[Any]:
        """Read each worker's result in turn; raise the first failure after all."""

        errors: list[Exception] = []
        for worker in workers:
            try:
                yield worker.result()
            except Exception as exc:
                errors.append(exc)
        if errors:
            raise errors[0]

    def map_partition_invocations(
        self, func: Callable[[object], object], requests: Sequence[object]
    ) -> tuple[object, ...]:
        workers = self.worker_processes[: len(requests)]
        if not workers or len(requests) <= 1:
            return tuple(func(request) for request in requests)
        indexed = tuple(enumerate(requests))
        submitted: list[WorkerProcess] = []
        errors: list[Exception] = []
        for offset, worker in enumerate(workers):
            try:
                worker.send(MapPartitions(func, indexed[offset :: len(workers)]))
                submitted.append(worker)
            except Exception as exc:
                errors.append(exc)
        results: dict[int, object] = {}
        for batch_results in self.collect_results(submitted):
            results.update(batch_results)
        if errors:
            raise errors[0]
        return tuple(results[index] for index in range(len(requests)))

    @property
    def uses_fork_inherited_contexts(self) -> bool:
        return True

    def install_execution_bundle(
        self, execution_bundle: CompiledExecutionBundle
    ) -> None:
        ForkInheritedWorkerExecutionState.install(execution_bundle)

    def clear_execution_bundle(self) -> None:
        ForkInheritedWorkerExecutionState.clear()

    def run_worker_lanes(
        self,
        *,
        pipeline_definition: List[AbstractStep],
        worker_lane_execution_plan: WorkerLaneExecutionPlan,
        parent_contexts: Mapping[str, ExecutingContext],
    ) -> Dict[str, ExecutionResult]:
        return self._runner.run(worker_lane_execution_plan)


@dataclass(frozen=True)
class PooledWorkerExecutorResources(UsesForkInheritedContextsWorkerExecutorResources):
    """Thread/process pool execution resources."""

    _executor: concurrent.futures.Executor
    cancellation: ExecutionCancellationSignal | None

    @property
    def executor(self) -> concurrent.futures.Executor:
        return self._executor

    def execution_context(self):
        return self._executor

    def map_partition_invocations(
        self, func: Callable[[object], object], requests: Sequence[object]
    ) -> tuple[object, ...]:
        return tuple(self._executor.map(func, requests))

    def contexts_snapshot(
        self,
        execution_bundle: CompiledExecutionBundle,
    ) -> Dict[str, CompiledContext]:
        return dict(execution_bundle.transport_contexts)

    def run_worker_lanes(
        self,
        *,
        pipeline_definition: List[AbstractStep],
        worker_lane_execution_plan: WorkerLaneExecutionPlan,
        parent_contexts: Mapping[str, ExecutingContext],
    ) -> Dict[str, ExecutionResult]:
        future_to_worker_slot = self._submit_lanes(
            pipeline_definition,
            worker_lane_execution_plan,
        )
        return self._collect_lane_results(
            future_to_worker_slot,
            pipeline_definition,
            worker_lane_execution_plan,
            parent_contexts,
        )

    def _submit_lanes(
        self,
        pipeline_definition: List[AbstractStep],
        execution_plan: WorkerLaneExecutionPlan,
    ) -> Dict[concurrent.futures.Future, str]:
        pipeline_definition = FunctionStepTransportAuthority.normalize_pipeline(
            pipeline_definition
        )
        future_to_worker_slot: Dict[concurrent.futures.Future, str] = {}
        for worker_slot, lane_contexts in execution_plan.active_lane_items():
            try:
                future = self._executor.submit(
                    execute_worker_lane,
                    pipeline_definition,
                    lane_contexts,
                    execution_plan.lane_context(worker_slot),
                    execution_plan.runtime_observation_mode,
                    self.cancellation,
                    self.use_multiprocessing,
                )
                future_to_worker_slot[future] = worker_slot
            except Exception as submit_error:
                logger.error(
                    f"🔥 ORCHESTRATOR ERROR: Failed to submit lane {worker_slot}: {submit_error}",
                    exc_info=True,
                )
                raise
        return future_to_worker_slot

    def _collect_lane_results(
        self,
        future_to_worker_slot: Mapping[concurrent.futures.Future, str],
        pipeline_definition: List[AbstractStep],
        execution_plan: WorkerLaneExecutionPlan,
        parent_contexts: Mapping[str, ExecutingContext],
    ) -> Dict[str, ExecutionResult]:
        execution_results: Dict[str, ExecutionResult] = {}
        lane_errors: list[Exception] = []
        for future in concurrent.futures.as_completed(future_to_worker_slot):
            worker_slot = future_to_worker_slot[future]

            try:
                lane_results = future.result()
                execution_results.update(lane_results)
                for result in lane_results.values():
                    result.runtime_observation.merge_into(parent_contexts)
            except Exception as exc:
                _pooled_worker_lane_runner_emit_lane_error(
                    exc,
                    lane_context=execution_plan.lane_context(worker_slot),
                    pipeline_definition=pipeline_definition,
                )
                lane_errors.append(exc)
        if lane_errors:
            if self.cancellation is not None:
                self.cancellation.raise_if_requested("after collecting worker lanes")
            raise lane_errors[0]
        return execution_results

    def release_parent_runtime_resources(
        self,
        execution_bundle: CompiledExecutionBundle,
    ) -> None:
        """Release shared state only after every thread-backed lane has joined."""

        if self.use_multiprocessing:
            return
        _release_runtime_resources(
            execution_bundle.transport_contexts.values(),
            owner="threaded execution",
        )

    def shutdown_executor(self) -> None:
        try:
            self._executor.shutdown(wait=True, cancel_futures=False)
        except concurrent.futures.process.BrokenProcessPool as exc:
            logger.warning(
                "ORCHESTRATOR: Executor shutdown failed due to broken process "
                f"pool (workers were killed externally): {exc}"
            )

        except Exception as exc:
            logger.warning(f"ORCHESTRATOR: Executor shutdown failed: {exc}")

    def cancel_execution(self) -> int:
        if self.cancellation is not None:
            self.cancellation.request()
        self._executor.shutdown(wait=False, cancel_futures=True)
        return 0


@dataclass(frozen=True)
class ProcessWorkerExecutorResources(PooledWorkerExecutorResources):
    """Process-pool resources with exact ownership of child cancellation."""

    _executor: concurrent.futures.ProcessPoolExecutor

    def cancel_execution(self) -> int:
        processes = self._executor._processes
        owned_processes = tuple(processes.values()) if processes is not None else ()
        terminated = 0
        for process in owned_processes:
            if process.is_alive():
                process.terminate()
                terminated += 1
        PooledWorkerExecutorResources.cancel_execution(self)
        return terminated


@dataclass(frozen=True)
class ThreadedWorkerExecutorResources(
    ContextsSnapshotMixin,
    PooledWorkerExecutorResources,
):
    """Thread workers share the prepared in-process execution graph."""


@dataclass(frozen=True)
class PreparedForkWorkerExecutorResources(ForkInheritedWorkerExecutorResources):
    """Prepared process resources with isolated ownership for each execution."""

    _runner: PreparedForkWorkerLaneRunner = field(repr=False, compare=False)
    cancellation: ExecutionCancellationSignal
    progress_queue: ProgressQueue
    log_file_base: str | None = None
    _execution_bundle: CompiledExecutionBundle | None = field(
        default=None, init=False, repr=False, compare=False
    )
    _leased: list[WorkerProcess] = field(
        default_factory=list, init=False, repr=False, compare=False
    )
    _retire_workers: bool = field(default=False, init=False, repr=False, compare=False)

    def install_execution_bundle(
        self, execution_bundle: CompiledExecutionBundle
    ) -> None:
        object.__setattr__(self, "_execution_bundle", execution_bundle)

    def clear_execution_bundle(self) -> None:
        object.__setattr__(self, "_execution_bundle", None)

    @contextlib.contextmanager
    def execution_context(self):
        try:
            yield
        except BaseException:
            object.__setattr__(self, "_retire_workers", True)
            raise
        finally:
            self.shutdown_executor()

    def run_worker_lanes(
        self,
        *,
        pipeline_definition: List[AbstractStep],
        worker_lane_execution_plan: WorkerLaneExecutionPlan,
        parent_contexts: Mapping[str, ExecutingContext],
    ) -> Dict[str, ExecutionResult]:
        execution_bundle = self._execution_bundle
        if execution_bundle is None:
            raise RuntimeError(
                "Prepared workers require an installed execution bundle and cancellation scope."
            )
        self.cancellation.raise_if_requested("before prepared worker checkout")
        lane_items = cast(
            list[tuple[str, list[tuple[str, list[str]]]]],
            list(worker_lane_execution_plan.active_lane_items()),
        )
        self._leased.extend(self._runner.acquire(len(lane_items)))
        submitted: list[WorkerProcess] = []
        for (worker_slot, lane_keys), worker in zip(
            lane_items, self._leased, strict=True
        ):
            self.cancellation.raise_if_requested("before prepared worker submission")
            payload = pickle.dumps(
                execution_bundle.for_transport_serialization(
                    context_keys=[
                        context_key
                        for _axis_id, context_keys in lane_keys
                        for context_key in context_keys
                    ],
                ),
                protocol=pickle.HIGHEST_PROTOCOL,
            )
            worker.send(
                ExecuteShippedLane(
                    lane_axis_context_keys=lane_keys,
                    lane_context=worker_lane_execution_plan.lane_context(worker_slot),
                    runtime_observation_mode=worker_lane_execution_plan.runtime_observation_mode,
                    bundle_payload=payload,
                    log_file_base=self.log_file_base,
                )
            )
            submitted.append(worker)
        results: Dict[str, ExecutionResult] = {}
        for lane_results in self.collect_results(submitted):
            results.update(lane_results)
            for result in lane_results.values():
                result.retire_workers_if_stopped(self)
                result.runtime_observation.merge_into(parent_contexts)
        self.cancellation.raise_if_requested("after prepared worker execution")
        return results

    @property
    def worker_processes(self) -> list[WorkerProcess]:
        return self._leased

    def collect_results(self, workers: Sequence[WorkerProcess]) -> Iterable[Any]:
        """Read results as workers finish, forwarding their progress meanwhile."""

        pending = {worker.connection: worker for worker in workers}
        while pending:
            for connection in wait_for_worker_connections(tuple(pending)):
                result = pending[connection].receive(self.progress_queue)
                if result is not None:
                    del pending[connection]
                    yield result.payload

    def cancel_execution(self) -> int:
        object.__setattr__(self, "_retire_workers", True)
        self.cancellation.request()
        terminated = 0
        for worker in self._leased:
            if worker.process.is_alive():
                worker.process.terminate()
                terminated += 1
        return terminated

    def shutdown_executor(self) -> None:
        if not self._leased:
            return
        workers = list(self._leased)
        self._leased.clear()
        retire = self._retire_workers
        if not retire:
            try:
                for worker in workers:
                    worker.send(FinishExecution())
                for _ in self.collect_results(workers):
                    pass
            except BaseException:
                self._runner.release(workers, retire=True)
                raise
        self._runner.release(workers, retire=retire)


def _pooled_worker_lane_runner_emit_lane_error(exc: Exception, *, lane_context: WorkerLaneExecutionContext, pipeline_definition: List[AbstractStep]) -> None:
    import traceback

    full_traceback = traceback.format_exc()
    error_msg = (
        f"Worker lane {lane_context.worker_slot} generated an exception during "
        f"execution: {exc}"
    )
    logger.error(f"🔥 ORCHESTRATOR ERROR: {error_msg}", exc_info=True)
    logger.error(
        f"🔥 ORCHESTRATOR FULL TRACEBACK for worker lane "
        f"{lane_context.worker_slot}:\n{full_traceback}"
    )
    lane_context.emit(
        axis_id=lane_context.owned_partition_values[0],
        step_name=PIPELINE_PROGRESS_STEP_NAME,
        phase=AxisErrorProgressPhase,
        status=ErrorProgressStatus,
        completed=0,
        total=len(pipeline_definition),
        percent=0.0,
        error=str(exc),
        traceback=full_traceback,
    )


def inline_worker_lane_runner_run(_cancellation: ExecutionCancellationSignal, pipeline_definition: List[AbstractStep], execution_plan: WorkerLaneExecutionPlan) -> Dict[str, ExecutionResult]:
    active_lanes = execution_plan.active_lane_items()
    if len(active_lanes) != 1:
        raise RuntimeError(
            "Inline worker lane execution requires exactly one active lane, "
            f"got {len(active_lanes)}."
        )

    worker_slot, lane_contexts = active_lanes[0]
    return execute_worker_lane(
        pipeline_definition=pipeline_definition,
        lane_axis_contexts=lane_contexts,
        lane_context=execution_plan.lane_context(worker_slot),
        runtime_observation_mode=execution_plan.runtime_observation_mode,
        cancellation=_cancellation,
    )
