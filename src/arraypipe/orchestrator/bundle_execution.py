"""Execution of a compiled bundle for :class:`PipelineOrchestrator`."""

from __future__ import annotations

import logging
from concurrent.futures.process import BrokenProcessPool
from contextlib import ExitStack
from dataclasses import dataclass
from types import MappingProxyType
from typing import (
    Dict,
    List,
    Optional,
)

from arraypipe.callable.completion_selection import CompletionSelection, DeclaredCompletions
from arraypipe.callable.runtime_batch_executors import RuntimeBatchExecutionDomain
from arraypipe.context.processing_context import CompiledContext, ExecutingContext
from arraypipe.array_pipeline.compiled_execution import CompiledRuntimeEnvironmentPlan
from arraypipe.runtime.viewer.viewer_lifecycle import ManagedViewerLifecycleMixin
from arraypipe.execution.orchestrator_states import (
    OrchestratorExecFailed,
    OrchestratorExecuting,
    OrchestratorReady,
)
from arraypipe.orchestrator.bundle_dataset_validation import validate_dataset_scoped_contexts
from arraypipe.orchestrator.bundle_execution_results import (
    BundleExecutionExtras,
    BundleExecutionResults,
    BundleExecutionTargetFields,
    BundleRuntimeFields,
    actual_max_workers,
    project_execution_state,
)
from arraypipe.orchestrator.bundle_visualizer_lifecycle import (
    _emit_execution_progress,
    bootstrap_execution_visualizers,
    settle_viewer_state,
    stop_execution_visualizers,
)
from arraypipe.execution.cancellation import ExecutionCancelledError
from arraypipe.orchestrator.dataset_step_execution import execute_dataset_scoped_steps
from arraypipe.orchestrator.execution_result import (
    ExecutionSucceeded,
    OmitRuntimeRecords,
    RuntimeExecutionObservation,
)
from arraypipe.orchestrator.worker_lanes import WorkerLaneExecutionPlan
from arraypipe.progress.types import (
    ProgressExecutionContext,
    ProgressQueue,
    SuccessProgressPhase,
    SuccessProgressStatus,
    progress_queue_scope,
    set_progress_queue,
)
from arraypipe.steps.abstract import AbstractStep
from arraypipe.array_steps.metadata_targets import WorkspaceMetadataTarget
from arraypipe.util.post_execute import PostExecuteHook
from arraypipe.application import Application
import concurrent.futures
import multiprocessing
import os
from typing import Any
from arraypipe.execution.native_threading import configure_native_thread_count
from arraypipe.execution.cancellation import ExecutionCancellationSignal
from arraypipe.orchestrator.fork_worker_lane_runners import (
    ForkInheritedWorkerLaneRunner,
    PreparedForkWorkerLaneRunner,
)
from arraypipe.orchestrator.worker_executor_resources import (
    ForkInheritedWorkerExecutorResources,
    InlineWorkerExecutorResources,
    PreparedForkWorkerExecutorResources,
    ProcessWorkerExecutorResources,
    ThreadedWorkerExecutorResources,
)
from arraypipe.orchestrator.worker_lane_execution import _configure_worker_logging
from arraypipe.orchestrator.worker_lane_runners import WorkerExecutorResources
from arraypipe.util.process_environment import ProcessEnvironment
from python_introspect import project_dataclass


logger = logging.getLogger(__name__)


def worker_executor_factory_create(_log_file_base: str | None, _progress_queue: ProgressQueue, _cancellation: ExecutionCancellationSignal, *, runtime_environment: CompiledRuntimeEnvironmentPlan, actual_max_workers: int, prepared_worker_runner: PreparedForkWorkerLaneRunner | None = None) -> WorkerExecutorResources:
    multiprocessing_context = multiprocessing.get_context(
        runtime_environment.multiprocessing_start_method.value
    )
    if actual_max_workers == 1:
        configure_native_thread_count(1)
        return InlineWorkerExecutorResources(
            multiprocessing_context=multiprocessing_context,
            use_multiprocessing=not runtime_environment.use_threading,
            cancellation=_cancellation,
        )
    if (
        not runtime_environment.use_threading
        and runtime_environment.multiprocessing_start_method.uses_fork
    ):
        if prepared_worker_runner is not None:
            return PreparedForkWorkerExecutorResources(
                multiprocessing_context=multiprocessing_context,
                use_multiprocessing=True,
                _runner=prepared_worker_runner,
                cancellation=_cancellation,
                log_file_base=_log_file_base,
                progress_queue=_progress_queue,
            )
        return ForkInheritedWorkerExecutorResources(
            multiprocessing_context=multiprocessing_context,
            use_multiprocessing=True,
            _runner=ForkInheritedWorkerLaneRunner(multiprocessing_context),
        )
    if runtime_environment.use_threading:
        executor = concurrent.futures.ThreadPoolExecutor(
            max_workers=actual_max_workers
        )
        return ThreadedWorkerExecutorResources(
            multiprocessing_context=multiprocessing_context,
            use_multiprocessing=False,
            _executor=executor,
            cancellation=_cancellation,
        )
    executor = _worker_executor_factory_process_pool_executor(_log_file_base, _progress_queue, 
        multiprocessing_context,
        actual_max_workers,
    )
    return ProcessWorkerExecutorResources(
        multiprocessing_context=multiprocessing_context,
        use_multiprocessing=True,
        _executor=executor,
        cancellation=None,
    )


def _worker_executor_factory_process_pool_executor(_log_file_base: str | None, _progress_queue: ProgressQueue, multiprocessing_context: Any, actual_max_workers: int) -> concurrent.futures.ProcessPoolExecutor:
    return concurrent.futures.ProcessPoolExecutor(
        max_workers=actual_max_workers,
        mp_context=multiprocessing_context,
        initializer=_configure_worker_process,
        initargs=(_progress_queue, _log_file_base),
    )


def _configure_worker_process_runtime(
    progress_queue: ProgressQueue | None = None,
) -> int:
    """Prepare process-local signals, thread caps, and progress transport."""

    WorkerExecutorResources.initialize_process_signals()

    log_level_variable = Application.active().environment_variable("LOG_LEVEL")
    worker_log_level_name = os.environ.get(log_level_variable, "INFO").upper()
    worker_log_levels = logging.getLevelNamesMapping()
    if worker_log_level_name not in worker_log_levels:
        raise ValueError(f"Unknown {log_level_variable}: {worker_log_level_name!r}")
    worker_log_level = worker_log_levels[worker_log_level_name]
    if not isinstance(worker_log_level, int):
        raise ValueError(f"Unknown {log_level_variable}: {worker_log_level_name!r}")

    if not ProcessEnvironment.cpu_only_mode():
        os.environ.pop(Application.active().environment_variable("SUBPROCESS_NO_GPU"), None)
        os.environ.pop("POLYSTORE_SUBPROCESS_NO_GPU", None)
    ProcessEnvironment.project_dependency_import_policy()

    configure_native_thread_count(1)

    if progress_queue is not None:
        set_progress_queue(progress_queue)
    return worker_log_level


def _configure_worker_process(
    progress_queue: ProgressQueue | None = None,
    log_file_base: str | None = None,
) -> None:
    """Prepare process-local registries, logging, and progress transport."""

    worker_log_level = _configure_worker_process_runtime(progress_queue)
    if log_file_base is None:
        logging.basicConfig(level=worker_log_level)
    else:
        _configure_worker_logging(log_file_base)
    logging.getLogger().setLevel(worker_log_level)
    logging.getLogger(Application.active().name).setLevel(worker_log_level)


# =============================================================================
# Worker protocol: the commands a parent sends and the replies a worker answers
# =============================================================================




logger = logging.getLogger(__name__)


@dataclass(frozen=True, kw_only=True)
class BundleExecutionControls(BundleRuntimeFields, ProgressExecutionContext):
    """Invocation controls without a separately supplied compiled target."""

    max_workers: Optional[int]
    visualizer: ManagedViewerLifecycleMixin | None
    log_file_base: Optional[str]
    progress_queue: ProgressQueue
    completion_selection: CompletionSelection = DeclaredCompletions()


@dataclass(frozen=True, kw_only=True)
class BundleExecutionRequest(BundleExecutionTargetFields, BundleExecutionControls):
    """A compiled target and its execution-owned controls."""

    def create_execution_context(
        self,
        compiled: CompiledContext,
        scopes: ExitStack,
    ) -> ExecutingContext:
        """Open a parent dataset context within this execution's resource lifetime.

        An application may initialize its typed execution values here, before any
        reuse lookup. Such values remain outside compiled facts and authored kwargs.
        """
        return scopes.enter_context(compiled.executing())

    def bootstrap_visualizers(
        self,
        *,
        orchestrator: PipelineOrchestrator,
        validated: ValidatedBundleExecution,
    ) -> list[ManagedViewerLifecycleMixin]:
        if self.visualizer is not None:
            return []
        return bootstrap_execution_visualizers(
            orchestrator=orchestrator,
            compiled_contexts=validated.compiled_contexts,
            progress_queue=validated.progress_queue,
            progress_context=validated,
        )

    @property
    def pipeline_definition(self) -> List[AbstractStep]:
        return list(self.execution_bundle.pipeline_definition)

    @property
    def compiled_contexts(self) -> Dict[str, CompiledContext]:
        return dict(self.execution_bundle.runtime_contexts)


@dataclass(frozen=True)
class ValidatedBundleExecution(ProgressExecutionContext):
    """Validated execution inputs plus defaults derived from orchestrator state."""

    pipeline_definition: List[AbstractStep]
    compiled_contexts: Dict[str, CompiledContext]
    actual_max_workers: int
    progress_queue: ProgressQueue
    runtime_environment: CompiledRuntimeEnvironmentPlan

    def worker_lane_execution_plan(
        self,
        *,
        request: BundleExecutionRequest,
        worker_assignment_plan: WorkerAssignmentPlan,
    ) -> WorkerLaneExecutionPlan:
        return WorkerLaneExecutionPlan(
            execution_id=self.execution_id,
            subject_id=self.subject_id,
            debug_execution_policy=request.debug_execution_policy,
            assignments=worker_assignment_plan,
            runtime_observation_mode=request.runtime_observation_mode,
        )


def execute_bundle_request(
    orchestrator: PipelineOrchestrator,
    request: BundleExecutionRequest,
) -> BundleExecutionResults:
    """Execute compiled contexts through the runtime worker lanes."""

    request.completion_selection.admit_execution()
    validated = validate_bundle_execution(orchestrator, request)
    if validated is None:
        return BundleExecutionResults()

    cancellation = orchestrator._execution_cancellation.begin()
    try:
        cancellation.raise_if_requested("before viewer bootstrap")
        visualizers = request.bootstrap_visualizers(
            orchestrator=orchestrator,
            validated=validated,
        )
    except BaseException:
        orchestrator._execution_cancellation.finish(cancellation)
        raise

    try:
        with progress_queue_scope(validated.progress_queue):
            try:
                with ExitStack() as framework_resources, ExitStack() as runtime_scopes:
                    executing_contexts = {
                        context_key: request.create_execution_context(context, runtime_scopes)
                        for context_key, context in validated.compiled_contexts.items()
                    }
                    orchestrator._state = OrchestratorExecuting
                    logger.info(
                        f"Starting execution for {len(validated.compiled_contexts)} axis values "
                        f"with max_workers={validated.actual_max_workers}."
                    )

                    execution_bundle = request.execution_bundle
                    execution_results = BundleExecutionResults()
                    dataset_runtime_observation = RuntimeExecutionObservation()
                    requires_worker_pool = _requires_worker_pool(validated)
                    try:
                        if not requires_worker_pool:
                            execution_results = BundleExecutionResults(
                                {
                                    axis_id: ExecutionSucceeded(axis_id=axis_id)
                                    for axis_id in execution_bundle.axis_ids
                                }
                            )
                            cancellation.raise_if_requested("before dataset execution")
                            dataset_result = execute_dataset_scoped_steps(
                                executing_contexts,
                                progress_queue=validated.progress_queue,
                                progress_context=validated,
                                completion_selection=request.completion_selection,
                                executor_resources=None,
                            )
                            dataset_runtime_observation = dataset_result.runtime_observation
                            dataset_result.project_dataset_outcome(execution_results)
                        else:
                            executor_resources = worker_executor_factory_create(request.log_file_base, validated.progress_queue, cancellation, 
                                runtime_environment=validated.runtime_environment,
                                actual_max_workers=validated.actual_max_workers,
                                prepared_worker_runner=request.prepared_worker_runner,
                            )

                            framework_resources.callback(
                                executor_resources.release_parent_runtime_resources,
                                request.execution_bundle,
                            )
                            executor_resources.install_execution_bundle(execution_bundle)
                            orchestrator._executor_resources = executor_resources
                            try:
                                with executor_resources.execution_context():
                                    worker_assignment_plan = executor_resources.plan_worker_lanes(
                                        actual_max_workers=validated.actual_max_workers,
                                        execution_bundle=execution_bundle,
                                        worker_assignments=execution_bundle.worker_assignments,
                                    )
                                    worker_lane_execution_plan = validated.worker_lane_execution_plan(
                                        request=request,
                                        worker_assignment_plan=worker_assignment_plan,
                                    )
                                    lane_results = executor_resources.run_worker_lanes(
                                        pipeline_definition=validated.pipeline_definition,
                                        worker_lane_execution_plan=worker_lane_execution_plan,
                                        parent_contexts=executing_contexts,
                                    )
                                    # Lanes finish in any order; results follow the compiled axis order.
                                    execution_results = BundleExecutionResults(
                                        {
                                            axis_id: lane_results[axis_id]
                                            for axis_id in sorted(
                                                lane_results,
                                                key=execution_bundle.axis_ids.index,
                                            )
                                        }
                                    )
                                    for result in execution_results.values():
                                        result.raise_if_cancelled()
                                    cancellation.raise_if_requested("after worker execution")
                                    if execution_results.is_success():
                                        dataset_result = execute_dataset_scoped_steps(
                                            executing_contexts,
                                            progress_queue=validated.progress_queue,
                                            progress_context=validated,
                                            completion_selection=request.completion_selection,
                                            executor_resources=(
                                                executor_resources
                                                if validated.actual_max_workers > 1
                                                else None
                                            ),
                                        )
                                        dataset_runtime_observation = (
                                            dataset_result.runtime_observation
                                        )
                                        dataset_result.project_dataset_outcome(
                                            execution_results
                                        )
                                    executor_resources.shutdown_executor()
                            except BrokenProcessPool as exc:
                                logger.warning(
                                    "ORCHESTRATOR: Executor context exit failed due to broken process "
                                    f"pool (workers were killed externally): {exc}"
                                )
                                if not execution_results or execution_results.is_success():
                                    # A failed dataset-scoped partition/finalizer after successful axes
                                    # must not become a successful pipeline without its output.
                                    raise
                            finally:
                                executor_resources.clear_execution_bundle()
                                orchestrator._executor_resources = None

                        if execution_results.is_success():
                            PostExecuteHook.run_all(
                                executing_contexts,
                                execution_results,
                                dataset_runtime_observation,
                            )
                    finally:
                        WorkspaceMetadataTarget.finalize_completed_dataset(
                            executing_contexts,
                            runtime_observations=(
                                RuntimeExecutionObservation.from_completed_outputs(
                                    executing_contexts
                                ),
                            ),
                        )
                if execution_results.is_success():
                    viewer_states_by_port = settle_viewer_state(
                        visualizers,
                        progress_queue=validated.progress_queue,
                        progress_context=validated,
                    )
                else:
                    viewer_states_by_port = MappingProxyType({})
                project_execution_state(orchestrator, execution_results)
                if execution_results.is_success():
                    _emit_execution_progress(
                        progress_queue=validated.progress_queue,
                        progress_context=validated,
                        step_name="pipeline",
                        phase=SuccessProgressPhase,
                        status=SuccessProgressStatus,
                        completed=len(validated.pipeline_definition),
                        total=len(validated.pipeline_definition),
                        percent=100.0,
                    )
                return BundleExecutionResults(
                    execution_results,
                    extras=BundleExecutionExtras(
                        viewer_states_by_port=viewer_states_by_port,
                        runtime_observation=dataset_runtime_observation,
                    ),
                    executed_contexts=executing_contexts,
                )
            except ExecutionCancelledError:
                orchestrator._state = OrchestratorReady
                logger.info("Compiled bundle execution cancelled")
                raise
            except Exception as exc:
                orchestrator._state = OrchestratorExecFailed
                logger.error(f"Failed to execute compiled bundle: {exc}")
                raise
            finally:
                stop_execution_visualizers(visualizers)
    finally:
        orchestrator._execution_cancellation.finish(cancellation)


def validate_bundle_execution(
    orchestrator: PipelineOrchestrator,
    request: BundleExecutionRequest,
) -> ValidatedBundleExecution | None:
    """Validate execute-compiled-bundle invariants before worker setup."""

    pipeline_definition = request.pipeline_definition
    compiled_contexts = request.compiled_contexts
    if not orchestrator.is_initialized():
        raise RuntimeError("Orchestrator must be initialized before executing.")
    if not pipeline_definition:
        raise ValueError("A valid (stateless) pipeline definition must be provided.")
    if not compiled_contexts:
        logger.warning("No compiled contexts provided for execution.")
        return None
    dataset_step_indexes = validate_dataset_scoped_contexts(compiled_contexts)
    if (
        dataset_step_indexes
        and request.runtime_observation_mode is OmitRuntimeRecords
    ):
        raise ValueError(
            "Dataset-scoped FunctionSteps require a runtime observation mode "
            "that returns records, so compiled artifact inputs are available "
            "after worker execution."
        )
    runtime_environment = request.execution_bundle.runtime_environment
    return project_dataclass(
        ValidatedBundleExecution,
        request,
        pipeline_definition=pipeline_definition,
        compiled_contexts=compiled_contexts,
        actual_max_workers=actual_max_workers(
            request.execution_bundle,
            request.max_workers,
        ),
        runtime_environment=runtime_environment,
    )


def _requires_worker_pool(validated: ValidatedBundleExecution) -> bool:
    """Return whether compiled steps need axis worker lanes or partition fanout."""
    for context in validated.compiled_contexts.values():
        for plan in context.step_plans.values():
            if not plan.execution_scope.spans_dataset:
                return True
            if validated.actual_max_workers > 1 and plan.has_batch_executor(
                RuntimeBatchExecutionDomain.ARTIFACT_PARTITIONS
            ):
                return True
    return False
