"""Worker execution phase for ZMQ orchestrator runs."""

from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from multiprocessing.queues import Queue
from collections.abc import Callable
from python_introspect import project_dataclass

from arraypipe.execution.compiled_execution import CompiledExecutionBundle
from arraypipe.debug.debug_execution_policies import DebugExecutionPolicy
from arraypipe.orchestrator.orchestrator import PipelineOrchestrator
from arraypipe.orchestrator.bundle_execution import BundleExecutionControls, execute_bundle_request
from arraypipe.orchestrator.compiled_invocation import CompiledInvocation

from arraypipe.orchestrator.bundle_execution_results import (
    BundleExecutionExtras,
    BundleExecutionResults,
    BundleExecutionTargetFields,
)
from arraypipe.orchestrator.cancellation import ExecutionCancelledError
from arraypipe.progress.types import ProgressExecutionContext
from zmqruntime.execution.logs import ExecutionWorkerLogIdentity
from zmqruntime.messages import ExecutionRecord, ExecutionStatus

from arraypipe.application import Application

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True, kw_only=True)
class ZMQWorkerExecutionRequest(BundleExecutionTargetFields):
    """Inputs needed to run compiled pipeline work under the ZMQ server."""

    invocation: CompiledInvocation
    execution_bundle: CompiledExecutionBundle = field(init=False)
    execution_id: str
    orchestrator: PipelineOrchestrator
    progress_context: ProgressExecutionContext
    debug_execution_policy: DebugExecutionPolicy
    active_execution_record: ExecutionRecord
    forward_worker_progress: Callable[[Queue], None]

    def __post_init__(self) -> None:
        object.__setattr__(self, "execution_bundle", self.invocation.execution_bundle)

    def execute(self) -> BundleExecutionResults:
        """Return only after execution resources and progress forwarding finish."""
        log_dir = Application.active().xdg_paths().log_dir()
        log_dir.mkdir(parents=True, exist_ok=True)

        execution_bundle = self.execution_bundle
        worker_start_plan = execution_bundle.runtime_environment.worker_start
        logger.info(
            "[%s] Worker start method requested=%s resolved=%s reason=%s",
            self.execution_id,
            worker_start_plan.requested.value,
            worker_start_plan.resolved.value,
            worker_start_plan.reason,
        )

        worker_progress_queue = worker_start_plan.multiprocessing_context().Queue()
        with ThreadPoolExecutor(max_workers=1, thread_name_prefix="worker-progress") as progress_workers:
            progress_forwarder = progress_workers.submit(
                self.forward_worker_progress, worker_progress_queue,
            )
            try:
                self.raise_if_cancelled("before starting workers")
                logger.info(
                    "[%s] Passing %d compiled step(s) to worker execution",
                    self.execution_id,
                    len(execution_bundle.pipeline_definition),
                )
                execution_results: BundleExecutionResults = (
                    execute_bundle_request(
                        self.orchestrator,
                        self.invocation.create_request(
                            project_dataclass(
                                BundleExecutionControls,
                                self.progress_context,
                                max_workers=None,
                                visualizer=None,
                                log_file_base=str(ExecutionWorkerLogIdentity.base_path(log_dir, self.execution_id)),
                                progress_queue=worker_progress_queue,
                                runtime_observation_mode=self.runtime_observation_mode,
                                debug_execution_policy=self.debug_execution_policy,
                                prepared_worker_runner=self.prepared_worker_runner,
                            )
                        ),
                    )
                )
                self.active_execution_record.set_extra(
                    BundleExecutionExtras.EXECUTION_RECORD_KEY,
                    execution_results.extras,
                )
                return execution_results
            finally:
                worker_progress_queue.put(None)
                progress_forwarder.result()

    def raise_if_cancelled(self, phase: str) -> None:
        if self.active_execution_record.status == ExecutionStatus.CANCELLED.value:
            logger.info(
                "[%s] Execution cancelled %s, aborting",
                self.execution_id,
                phase,
            )
            raise ExecutionCancelledError("Execution cancelled by user")
