from __future__ import annotations

from collections.abc import Iterator, Sequence

import arraypipe.array_steps.function_execution  # noqa: F401  # registers FunctionStepExecutor


from dataclasses import dataclass
from functools import partial
from pathlib import Path
from types import MappingProxyType
from typing import Mapping

from arraypipe.artifact_store.runtime_artifact_batch import (
    RuntimeArtifactBatch,
    replace_runtime_artifact_payload,
)
from arraypipe.artifact_store.runtime_artifact_records import RuntimeArtifactLocation
from arraypipe.artifact_store.runtime_artifact_values import RuntimeValue
from arraypipe.callable.completion_reuse import CompletionIdentity
from arraypipe.callable.completion_selection import CompletionSelection, DeclaredCompletions
from arraypipe.array_callable.runtime_batch_contracts import RuntimeArtifactPartitionBatchRequest
from arraypipe.callable.runtime_batch_executors import RuntimeBatchExecutionDomain
from arraypipe.context.runtime_values import ExecutionScopedValue
from arraypipe.context.step_execution_observation import StepExecutionObservation
from arraypipe.array_pipeline.compiled_step_plan import (
    CompiledStepPlan,
    StepIndexNameFields,
)
from arraypipe.orchestrator.bundle_dataset_validation import validate_dataset_scoped_contexts
from arraypipe.orchestrator.bundle_execution_results import (
    _dataset_artifact_batch,
    _dataset_output_owner,
    _records_with_output,
    _runtime_record_snapshot,
)
from arraypipe.execution.bundle_visualizer_lifecycle import (
    DATASET_STEP_PROGRESS_HEARTBEAT_SECONDS,
    ProgressQueueObserverFields,
    _emit_execution_progress,
)
from arraypipe.execution.execution_control import ExecutionControlRequest
from arraypipe.orchestrator.execution_result import (
    ExecutionControlRequested,
    ExecutionResult,
    ExecutionSucceeded,
    MergeAllRuntimeRecords,
    RuntimeContextObservation,
    RuntimeExecutionObservation,
)
from arraypipe.progress.types import (
    BackgroundProgressHeartbeat,
    ProgressExecutionContext,
    ProgressQueue,
    RunningProgressPhase,
    RunningProgressStatus,
    StartedProgressStatus,
    StepCompletedProgressPhase,
    StepStartedProgressPhase,
    SuccessProgressStatus,
)
from arraypipe.array_steps.function_artifact_materialization import ArtifactMaterializationTargetPlan
from arraypipe.array_steps.metadata_targets import WorkspaceMetadataTarget
from polystore.constants import Backend

from arraypipe.context.processing_context import ExecutingContext
from arraypipe.orchestrator.worker_lane_runners import WorkerExecutorResources


class DatasetStepSchedule(ExecutionScopedValue):
    """Run each declared operation once unless the invocation supplies a schedule.

    A specialized schedule can repeat compiled operations while their executing
    context retains its live resources. Every yielded operation still enters a
    fresh step scope and passes through the existing completion, observation and
    failure boundaries. Mutable runtime state is not a recorded input: callers
    using it must declare the appropriate non-reusing completion policy.
    """

    def step_indexes(self, declared_indexes: Sequence[int]) -> Iterator[int]:
        yield from declared_indexes


class DatasetStepObserver(ExecutionScopedValue):
    """Observe dataset-scoped step lifecycle transitions inside one execution.

    The default implementation is a no-op so domains that do not attach a custom
    observer pay zero overhead. Domains attach a specialized subclass on
    ``ExecutingContext`` inside ``BundleExecutionRequest.create_execution_context``
    instead of smuggling execution hooks through step keyword arguments.
    """

    def before_step(
        self,
        step_index: int,
        step_plan: CompiledStepPlan,
        context: ExecutingContext,
    ) -> None:
        """Run immediately before a dataset-scoped step executes."""
        del step_index, step_plan, context

    def after_step(
        self,
        step_index: int,
        step_plan: CompiledStepPlan,
        context: ExecutingContext,
    ) -> None:
        """Run after a dataset-scoped step completes and records its outputs."""
        del step_index, step_plan, context

    def on_control_request(
        self,
        step_index: int,
        step_plan: CompiledStepPlan,
        context: ExecutingContext,
        request: ExecutionControlRequest,
    ) -> None:
        """Run when a dataset-scoped step requests execution control transfer."""
        del step_index, step_plan, context, request

    def on_step_failed(
        self,
        step_index: int,
        step_plan: CompiledStepPlan,
        context: ExecutingContext,
        error: BaseException,
    ) -> None:
        """Run when a dataset-scoped step raises an unhandled failure."""
        del step_index, step_plan, context, error


def execute_dataset_scoped_steps(
    executing_contexts: Mapping[str, ExecutingContext],
    *,
    progress_queue: ProgressQueue,
    progress_context: ProgressExecutionContext,
    heartbeat_interval_seconds: float = DATASET_STEP_PROGRESS_HEARTBEAT_SECONDS,
    executor_resources: WorkerExecutorResources | None = None,
    completion_selection: CompletionSelection = DeclaredCompletions(),
) -> ExecutionResult:
    """Return the dataset output owner's outcome after its step scopes close."""

    observation_cursors = {
        context_key: context.runtime_value_store.observation_cursor()
        for context_key, context in executing_contexts.items()
    }
    dataset_step_indexes = validate_dataset_scoped_contexts(executing_contexts)
    total_steps = max(next(iter(executing_contexts.values())).step_plans) + 1
    records_by_axis = _runtime_record_snapshot(executing_contexts)
    observations_by_context = {key: [] for key in executing_contexts}
    schedule_context = next(iter(executing_contexts.values()))
    schedule = schedule_context.runtime_execution_value(DatasetStepSchedule)
    observer = schedule_context.runtime_execution_value(DatasetStepObserver)
    for step_index in schedule.step_indexes(dataset_step_indexes):
        owner_context, owner_plan = _dataset_output_owner(
            executing_contexts,
            step_index,
        )
        with (
            owner_context.runtime_step_scope(),
            _DatasetStepProgressHeartbeat(
                progress_queue=progress_queue,
                progress_context=progress_context,
                step_index=step_index,
                step_name=owner_plan.step_name,
                total_steps=total_steps,
                interval_seconds=heartbeat_interval_seconds,
            ),
        ):
            observer.before_step(step_index, owner_plan, owner_context)
            try:
                owner_invocations = (
                    owner_plan.compiled_function_pattern.default_group.invocations
                )
                for invocation_position, owner_invocation in enumerate(
                    owner_invocations
                ):
                    contract = owner_invocation.contract
                    output_plans = tuple(
                        owner_invocation.select_outputs(
                            owner_plan.artifact_outputs
                        ).values()
                    )
                    resolved_output_plans = tuple(
                        output_plan.for_group(output_plan.require_single_group_key())
                        for output_plan in output_plans
                    )
                    batch = _dataset_artifact_batch(
                        executing_contexts=executing_contexts,
                        step_index=step_index,
                        invocation_position=invocation_position,
                        contract=contract,
                        records_by_axis=records_by_axis,
                        source_binding_plan=owner_plan.source_binding_plan,
                        source_image_set_identity_policy=(
                            owner_context.source_image_set_identity_policy
                        ),
                    )
                    kwargs = owner_invocation.kwargs_dict
                    batch_parameter = RuntimeArtifactBatch.require_parameter_name()
                    artifact_parameters = batch.artifact_parameter_values()
                    runtime_kwargs: dict[str, object] = {
                        batch_parameter: batch,
                        **artifact_parameters,
                    }
                    for param_type in contract.runtime_bound_parameter_types:
                        param_type.bind_dataset_scoped_kwarg(
                            runtime_kwargs, owner_context
                        )
                    context_parameter = owner_invocation.contract.runtime_context_parameter
                    if context_parameter is not None:
                        runtime_kwargs[context_parameter] = owner_context
                    conflicting_parameters = kwargs.keys() & runtime_kwargs.keys()
                    if conflicting_parameters:
                        raise ValueError(
                            f"Dataset-scoped callable "
                            f"{owner_invocation.contract.function_name!r} cannot provide "
                            "runtime-owned kwargs "
                            f"{tuple(sorted(conflicting_parameters))!r}."
                        )
                    runtime_callable = contract.resolve_runtime_callable()
                    partition_executor = contract.runtime_batch_executor(
                        RuntimeBatchExecutionDomain.ARTIFACT_PARTITIONS
                    )
                    if partition_executor is not None and executor_resources is not None:
                        compute = partial(
                            partition_executor,
                            RuntimeArtifactPartitionBatchRequest.from_contract(
                                contract,
                                artifact_batch=batch,
                                kwargs=kwargs,
                                runtime_context=(
                                    owner_context
                                    if context_parameter is not None
                                    else None
                                ),
                                map_partition_invocations=(
                                    executor_resources.map_partition_invocations
                                ),
                            ),
                        )
                    else:
                        compute = partial(runtime_callable, **kwargs, **runtime_kwargs)
                    record_dir = _completion_record_dir(
                        resolved_output_plans,
                        owner_plan=owner_plan,
                        owner_context=owner_context,
                    )
                    result = completion_selection.reuse_for(
                        step_index, contract.completion_reuse
                    ).complete(
                        identity=CompletionIdentity(
                            function=runtime_callable,
                            arguments=kwargs,
                            inputs=artifact_parameters,
                        ),
                        record_dir=record_dir,
                        compute=compute,
                    )
                    owner_axis_id = owner_context.require_axis_id()
                    for resolved_output_plan, output_payload in _unpack_dataset_outputs(
                        resolved_output_plans,
                        result,
                        callable_name=contract.function_name,
                    ):
                        runtime_value = RuntimeValue.normalize(
                            resolved_output_plan,
                            output_payload,
                            axis_id=owner_axis_id,
                        )
                        location = RuntimeArtifactLocation(
                            path=resolved_output_plan.path,
                            backend=Backend.MEMORY.value,
                        )
                        record = owner_context.runtime_value_store.replace(
                            runtime_value,
                            path=location.path,
                            backend=location.backend,
                        )
                        replace_runtime_artifact_payload(
                            owner_context.filemanager,
                            runtime_value.data,
                            location,
                        )
                        records_by_axis = _records_with_output(records_by_axis, record)

                materializations = ArtifactMaterializationTargetPlan.materialize(
                    owner_context,
                    owner_plan.require_function_execution_ready(),
                )
                projection_entries = WorkspaceMetadataTarget.observe_for_step(
                    owner_context,
                    owner_plan.require_function_execution_ready(),
                    artifact_materializations=materializations,
                )
                owner_context_key = next(
                    key
                    for key, context in executing_contexts.items()
                    if context is owner_context
                )
                observation = StepExecutionObservation.combine(
                    (
                        StepExecutionObservation.combine(
                            item.observation(owner_plan, owner_context)
                            for item in materializations
                        ),
                        StepExecutionObservation(
                            materialized_locations_by_address=MappingProxyType({}),
                            source_projection_entries_by_target={target: entry for target, entry in projection_entries.items()},
                        ),
                    )
                )
                owner_context.record_completed_step_outputs(observation)
                observations_by_context[owner_context_key].append(observation)
            except ExecutionControlRequest as request:
                observer.on_control_request(
                    step_index, owner_plan, owner_context, request
                )
                # Returning still unwinds both step scopes. Any cleanup error
                # discards this outcome and propagates instead of requesting action.
                return ExecutionControlRequested(
                    axis_id=owner_context.require_axis_id(),
                    request=request,
                    runtime_observation=RuntimeExecutionObservation.from_completed_outputs(
                        executing_contexts
                    ),
                )
            except BaseException as error:
                observer.on_step_failed(step_index, owner_plan, owner_context, error)
                raise
            observer.after_step(step_index, owner_plan, owner_context)
        _emit_execution_progress(
            progress_queue=progress_queue,
            progress_context=progress_context,
            step_name=owner_plan.step_name,
            phase=StepCompletedProgressPhase,
            status=SuccessProgressStatus,
            completed=step_index + 1,
            total=total_steps,
            percent=((step_index + 1) / total_steps) * 100.0,
        )

    return ExecutionSucceeded(
        axis_id=next(iter(executing_contexts.values())).require_axis_id(),
        runtime_observation=RuntimeExecutionObservation(
            contexts=tuple(
                RuntimeContextObservation.from_context(
                    context_key=context_key,
                    context=context,
                    records=records,
                    runtime_observation_mode=MergeAllRuntimeRecords,
                    outputs=StepExecutionObservation.combine(
                        observations_by_context[context_key]
                    ),
                )
                for context_key, context in executing_contexts.items()
                if (
                    records := context.runtime_value_store.observed_values_after(
                        observation_cursors[context_key]
                    )
                )
            )
        ),
    )


@dataclass(kw_only=True)
class _DatasetStepProgressHeartbeat(
    StepIndexNameFields,
    ProgressQueueObserverFields,
    BackgroundProgressHeartbeat,
):
    """Keep one compiler-owned dataset-scoped step visible while it is executing."""

    total_steps: int
    interval_seconds: float = DATASET_STEP_PROGRESS_HEARTBEAT_SECONDS

    def _on_enter(self) -> None:
        self._emit(StepStartedProgressPhase, StartedProgressStatus)

    def _on_tick(self) -> None:
        self._emit(RunningProgressPhase, RunningProgressStatus)

    def _emit(self, phase: type[ProgressPhase], status: type[ProgressStatus]) -> None:
        _emit_execution_progress(
            progress_queue=self.progress_queue,
            progress_context=self.progress_context,
            step_name=self.step_name,
            phase=phase,
            status=status,
            completed=self.step_index,
            total=self.total_steps,
            percent=(self.step_index / self.total_steps) * 100.0,
        )


def _completion_record_dir(
    resolved_output_plans: tuple[object, ...],
    *,
    owner_plan,
    owner_context: ExecutingContext,
) -> Path:
    if resolved_output_plans:
        return Path(resolved_output_plans[0].path).parent / "completions"
    base_dir = (
        owner_plan.analysis_results_dir
        or owner_plan.output_dir
        or owner_context.dataset_root
    )
    if base_dir is None:
        raise ValueError("Completion directory requires a dataset root or output directory.")
    return Path(base_dir) / "completions"


def _unpack_dataset_outputs(
    resolved_output_plans: tuple[object, ...],
    result: object,
    *,
    callable_name: str,
) -> tuple[tuple[object, object], ...]:
    if not resolved_output_plans:
        if result is not None:
            raise TypeError(
                f"Dataset-scoped callable {callable_name!r} declares zero artifact "
                f"outputs and must return None, got {type(result).__name__}."
            )
        return ()
    if len(resolved_output_plans) == 1:
        return ((resolved_output_plans[0], result),)
    if not isinstance(result, Mapping):
        expected_names = tuple(plan.name for plan in resolved_output_plans)
        raise TypeError(
            f"Dataset-scoped callable {callable_name!r} declares multiple artifact "
            f"outputs {expected_names!r} and must return a Mapping keyed by output "
            f"name, got {type(result).__name__}."
        )
    expected_keys = {plan.name for plan in resolved_output_plans}
    actual_keys = set(result.keys())
    missing = sorted(expected_keys - actual_keys)
    extra = sorted(actual_keys - expected_keys)
    if missing or extra:
        raise ValueError(
            f"Dataset-scoped callable {callable_name!r} returned output keys "
            f"mismatched with declared outputs: missing={missing!r}, extra={extra!r}."
        )
    return tuple((plan, result[plan.name]) for plan in resolved_output_plans)
