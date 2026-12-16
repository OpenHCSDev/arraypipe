from __future__ import annotations

from arraypipe.application import Application

import logging
import os
import pickle
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Self

from arraypipe.execution.cancellation import (
    ExecutionCancellationSignal,
    ExecutionCancelledError,
)
from arraypipe.orchestrator.execution_result import (
    ExecutionCancelled,
    RuntimeObservationMode,
)
from arraypipe.orchestrator.worker_commands import AnsweredWorkerCommand
from arraypipe.orchestrator.worker_lane_axis_execution import _execute_axis_with_sequential_combinations
from arraypipe.orchestrator.worker_lanes import (
    ForkInheritedWorkerExecutionState,
    WorkerLaneExecutionContext,
)
from arraypipe.payload.runtime_profile import RuntimeProfileLogger
import cProfile
import sys
import threading
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterator
from contextlib import contextmanager, nullcontext
from pathlib import Path
from arraypipe.util.process_environment import ProcessEnvironment


logger = logging.getLogger(__name__)


def _configure_worker_logging(log_file_base: str) -> None:
    """Configure worker-process logging under the parent execution log prefix."""

    worker_pid = os.getpid()
    worker_timestamp = int(time.time() * 1000000)
    worker_id = f"{worker_pid}_{worker_timestamp}"
    worker_log_file = f"{log_file_base}_worker_{worker_id}.log"

    root_logger = logging.getLogger()
    for handler in tuple(root_logger.handlers):
        root_logger.removeHandler(handler)
        handler.close()

    file_handler = logging.FileHandler(worker_log_file, encoding="utf-8")
    file_handler.setFormatter(
        logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s")
    )
    root_logger.addHandler(file_handler)
    root_logger.setLevel(logging.INFO)

    logging.getLogger(Application.active().name).setLevel(logging.INFO)


@dataclass(frozen=True)
class ExecuteInheritedLane(AnsweredWorkerCommand):
    """Execute one lane against the execution bundle this process holds."""

    lane_axis_context_keys: list[tuple[str, list[str]]]
    lane_context: WorkerLaneExecutionContext
    runtime_observation_mode: type[RuntimeObservationMode]

    @classmethod
    def for_plan(
        cls,
        execution_plan: Any,
        worker_slot: str,
        lane_axis_context_keys: list[tuple[str, list[str]]],
    ) -> Self:
        return cls(
            lane_axis_context_keys=lane_axis_context_keys,
            lane_context=execution_plan.lane_context(worker_slot),
            runtime_observation_mode=execution_plan.runtime_observation_mode,
        )

    def run(self, connection: Any) -> Dict[str, ExecutionResult]:
        execution_bundle = ForkInheritedWorkerExecutionState.require_current()
        return execute_worker_lane(
            pipeline_definition=list(execution_bundle.pipeline_definition),
            lane_axis_contexts=ForkInheritedWorkerExecutionState.resolve_lane_contexts(
                self.lane_axis_context_keys
            ),
            lane_context=self.lane_context,
            runtime_observation_mode=self.runtime_observation_mode,
        )


@dataclass(frozen=True)
class ExecuteShippedLane(ExecuteInheritedLane):
    """Install a pickled execution bundle, then execute one lane against it."""

    bundle_payload: bytes
    log_file_base: str | None

    def run(self, connection: Any) -> Dict[str, ExecutionResult]:
        if self.log_file_base is not None:
            _configure_worker_logging(self.log_file_base)
        ForkInheritedWorkerExecutionState.install(pickle.loads(self.bundle_payload))
        return ExecuteInheritedLane.run(self, connection)


def execute_worker_lane(
    pipeline_definition: List[AbstractStep],
    lane_axis_contexts: WorkerLaneAxisContexts,
    lane_context: WorkerLaneExecutionContext,
    runtime_observation_mode: type[RuntimeObservationMode],
    cancellation: ExecutionCancellationSignal | None = None,
    release_axis_resources: bool = True,
) -> Dict[str, ExecutionResult]:
    """Execute a deterministic worker lane: its partitions in order, in one slot."""

    with CProfileWorkerProfilingPolicy.from_environment().profile(
        lane_context
    ), RuntimeProfileLogger.run(
        execution_id=lane_context.execution_id,
        worker_slot=lane_context.worker_slot,
        owned_partition_values=tuple(lane_context.owned_partition_values),
    ):
        lane_results: Dict[str, ExecutionResult] = {}
        for axis_id, axis_contexts in lane_axis_contexts:
            if cancellation is not None:
                try:
                    cancellation.raise_if_requested(f"before axis {axis_id}")
                except ExecutionCancelledError as exc:
                    lane_results[axis_id] = ExecutionCancelled(
                        axis_id=axis_id,
                        error_message=str(exc),
                    )
                    break
            lane_results[axis_id] = _execute_axis_with_sequential_combinations(
                pipeline_definition=pipeline_definition,
                axis_contexts=axis_contexts,
                lane_context=lane_context,
                runtime_observation_mode=runtime_observation_mode,
                cancellation=cancellation,
                release_axis_resources=release_axis_resources,
            )
            try:
                lane_results[axis_id].raise_if_cancelled()
            except ExecutionCancelledError:
                break
        return lane_results


class WorkerProfilingPolicy(ABC):
    """Policy boundary for optional worker-side execution profiling."""

    @contextmanager
    @abstractmethod
    def profile(
        self,
        lane: WorkerLaneExecutionContext,
    ) -> Iterator[None]:
        """Profile a worker execution region when the policy is active."""
        yield


@dataclass(frozen=True)
class DisabledWorkerProfilingPolicy(WorkerProfilingPolicy):
    """No-op worker profiling policy."""

    @contextmanager
    def profile(
        self,
        lane: WorkerLaneExecutionContext,
    ) -> Iterator[None]:
        with nullcontext():
            yield


@dataclass(frozen=True)
class CProfileWorkerProfilingPolicy(WorkerProfilingPolicy):
    """Dump cProfile stats for worker execution regions."""

    output_dir: Path

    @classmethod
    def from_environment(cls) -> WorkerProfilingPolicy:
        profile_dir = ProcessEnvironment.worker_profile_directory()
        if profile_dir is None:
            return DisabledWorkerProfilingPolicy()
        if hasattr(sys, "monitoring"):
            return MonitoringCProfileWorkerProfilingPolicy(profile_dir)
        return ThreadLocalCProfileWorkerProfilingPolicy(profile_dir)

    @contextmanager
    def profile(
        self,
        lane: WorkerLaneExecutionContext,
    ) -> Iterator[None]:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        profiler = cProfile.Profile()
        profiler.enable()
        try:
            self.configure_profile_event_scope()
            yield
        finally:
            profiler.disable()
            profiler.dump_stats(
                str(
                    self.output_dir
                    / self.profile_filename(lane)
                )
            )

    @abstractmethod
    def configure_profile_event_scope(self) -> None:
        """Bind profiler events to the concrete runtime's execution thread."""

    def profile_filename(self, lane: WorkerLaneExecutionContext) -> str:
        owned = lane.owned_partition_values
        partition_token = "all" if not owned else "-".join(sorted(owned))
        fields = (lane.execution_id, lane.subject_id, lane.worker_slot, partition_token)
        return "__".join(self.filename_component(field) for field in fields) + ".prof"

    @staticmethod
    def filename_component(value: str) -> str:
        return "".join(
            character if character.isalnum() or character in {"-", "_"} else "_"
            for character in value
        )


@dataclass(frozen=True, slots=True)
class ThreadOwnedProfilerCallback:
    """Admit a profiling event only from its owning execution thread."""

    thread_id: int
    callback: Callable[..., object]

    def __call__(self, *event_arguments: object) -> object:
        if threading.get_ident() == self.thread_id:
            return self.callback(*event_arguments)
        return None


class ThreadLocalCProfileWorkerProfilingPolicy(CProfileWorkerProfilingPolicy):
    """Use cProfile's native thread-local scope on pre-monitoring runtimes."""

    def configure_profile_event_scope(self) -> None:
        """The native thread-local profiler needs no monitoring callback binding."""


class MonitoringCProfileWorkerProfilingPolicy(CProfileWorkerProfilingPolicy):
    """Scope interpreter-wide cProfile callbacks to the worker thread."""

    def configure_profile_event_scope(self) -> None:
        monitoring = sys.monitoring
        thread_id = threading.get_ident()
        event_ids = {
            value
            for value in vars(monitoring.events).values()
            if isinstance(value, int) and value > 0 and value & (value - 1) == 0
        }
        for event_id in sorted(event_ids):
            callback = monitoring.register_callback(
                monitoring.PROFILER_ID, event_id, None
            )
            if callback is not None:
                monitoring.register_callback(
                    monitoring.PROFILER_ID,
                    event_id,
                    ThreadOwnedProfilerCallback(thread_id, callback),
                )
