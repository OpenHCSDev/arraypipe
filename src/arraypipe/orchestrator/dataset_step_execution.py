from __future__ import annotations

from collections.abc import Iterator, Sequence

import arraypipe.array_steps.function_execution  # noqa: F401  # registers FunctionStepExecutor


from dataclasses import dataclass
from functools import partial
from pathlib import Path
from types import MappingProxyType

from arraypipe.artifact_store.runtime_artifact_batch import (
    RuntimeArtifactBatch,
    replace_runtime_artifact_payload,
)
from arraypipe.artifact_store.runtime_artifact_records import RuntimeArtifactLocation
from arraypipe.artifact_store.runtime_artifact_values import RuntimeValue
from arraypipe.callable.completion_reuse import CompletionIdentity
from arraypipe.callable.completion_selection import CompletionSelection, DeclaredCompletions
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
from arraypipe.orchestrator.bundle_visualizer_lifecycle import (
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
from collections.abc import Callable, Hashable, Mapping
from arraypipe.callable.callable_declarations import KeywordRuntimeParameter
from arraypipe.callable.runtime_batch_executors import runtime_callable_defaults
from arraypipe.payload.runtime_plane_projection import RuntimePlaneAxisValueProjection
import inspect
from collections.abc import MutableMapping
from typing import Any, TypeVar
from arraypipe.artifacts.specs import ArtifactSpecCollection
from arraypipe.array_callable.callable_contract import CallableContract
from arraypipe.array_callable.callable_declaration_values import RuntimeAdapterSpecContract
from arraypipe.callable.function_contract_metadata import FunctionContractAttribute
from arraypipe.array_callable.object_label_execution_modes import (
    NoSingletonRuntimeSlice,
    SingletonRuntimeSlice,
)
from arraypipe.array_callable.runtime_adapter_request import RuntimeAdapterRequest
from arraypipe.payload.aligned_image_execution_modes import (
    ImagePayloadExecutionMode,
    NaturalExecution,
)
from arraypipe.payload.runtime_plane_projection import (
    NO_PLANE_OUTPUT_PROJECTION,
    RuntimePlaneOutputProjection,
)
from arraypipe.util.artifact_key_selection import (
    ArtifactOutputPolicy,
    NativeReturnArtifactOutputPolicy,
)
from python_introspect import add_parameter_exclusions



_F = TypeVar("_F", bound=Callable[..., Any])

@dataclass(frozen=True, kw_only=True)
class RuntimeImageExecutionContext:
    """Source provenance and execution mode for an image-like invocation."""

    source_image_name: str | None
    execution_mode: type[ImagePayloadExecutionMode] = NaturalExecution
    plane_projection: RuntimePlaneAxisValueProjection | None = None

    @property
    def output_plane_projection(self) -> RuntimePlaneOutputProjection:
        """Return this context's output projection as a total nominal member."""
        return (
            NO_PLANE_OUTPUT_PROJECTION
            if self.plane_projection is None
            else self.plane_projection
        )

    def singleton_runtime_slice(
        self,
        *,
        execution_mode: type[ImagePayloadExecutionMode],
        candidate: SingletonRuntimeSlice,
    ) -> SingletonRuntimeSlice:
        """Select a singleton runtime slice only when per-plane execution has no image projection."""
        return execution_mode.select_singleton_runtime_slice(
            self.plane_projection,
            candidate=candidate,
            absent=NoSingletonRuntimeSlice(),
        )

    def contextualize_recorded_output(
        self,
        *,
        artifact_type: Any,
        source_payload: Any,
        output_value: Any,
        output_plan: Any,
        adapter: Any,
    ) -> Any:
        """Contextualize one recorded output using this source's projection status."""
        if self.plane_projection is None:
            return artifact_type.contextualize_output(
                source_payload,
                output_value,
                output_plan,
                NO_PLANE_OUTPUT_PROJECTION,
            )
        return artifact_type.contextualize_output_from_projector(
            source_payload, output_value, output_plan, adapter
        )

RuntimeAdapterFactory = Callable[[RuntimeAdapterRequest], object]

RuntimeCallableFactory = Callable[
    [Callable[..., object], "CallableContract"],
    Callable[..., object],
]

@dataclass(frozen=True)
class RuntimeAdapterSpec(RuntimeAdapterSpecContract):
    """Callable-owned runtime adapter injection contract."""

    parameter_name: str
    factory: RuntimeAdapterFactory
    manages_artifact_inputs: bool = False
    artifact_output_policy: type[ArtifactOutputPolicy] = (
        NativeReturnArtifactOutputPolicy
    )
    runtime_callable_factory: RuntimeCallableFactory | None = None

    def invocation_domain_inputs(
        self, contract: CallableContract,
    ) -> ArtifactSpecCollection:
        """Use declared context inputs when the callable has no raw image ABI."""
        if contract.accepts_implicit_main_flow_input:
            return ArtifactSpecCollection(())
        return contract.group_scope_inputs

    def __post_init__(self) -> None:
        if not self.parameter_name:
            raise ValueError("RuntimeAdapterSpec.parameter_name cannot be empty.")
        if not callable(self.factory):
            raise TypeError("RuntimeAdapterSpec.factory must be callable.")
        if (
            not isinstance(self.artifact_output_policy, type)
            or not issubclass(self.artifact_output_policy, ArtifactOutputPolicy)
            or inspect.isabstract(self.artifact_output_policy)
        ):
            raise TypeError(
                "RuntimeAdapterSpec.artifact_output_policy requires a concrete "
                "ArtifactOutputPolicy declaration."
            )
        if self.runtime_callable_factory is not None and not callable(
            self.runtime_callable_factory
        ):
            raise TypeError(
                "RuntimeAdapterSpec.runtime_callable_factory must be callable or None."
            )

    def require_parameter_name(self) -> str:
        """Return the callable ABI name for this adapter injection."""
        return self.parameter_name

    def validate_callable_signature(self, func: Callable[..., Any]) -> None:
        """Ensure the declared adapter parameter exists at declaration time."""
        parameter_name = self.require_parameter_name()
        if parameter_name in inspect.signature(func).parameters:
            return
        raise TypeError(
            "Runtime adapter declaration requires callable signature parameter "
            f"{parameter_name!r}."
        )

    def executable_callable(
        self,
        resolved_callable: Callable[..., object],
        contract: CallableContract,
    ) -> Callable[..., object]:
        """Build the executable callable from one ordinarily resolved callable."""
        factory = self.runtime_callable_factory
        if factory is None:
            return resolved_callable
        return factory(resolved_callable, contract)

def runtime_adapter(
    parameter_name: str,
    factory: RuntimeAdapterFactory,
    *,
    manages_artifact_inputs: bool = False,
    artifact_output_policy: type[
        ArtifactOutputPolicy
    ] = NativeReturnArtifactOutputPolicy,
    runtime_callable_factory: RuntimeCallableFactory | None = None,
) -> Callable[[_F], _F]:
    """Declare that a callable needs an invocation-scoped runtime adapter."""
    spec = RuntimeAdapterSpec(
        parameter_name=parameter_name,
        factory=factory,
        manages_artifact_inputs=manages_artifact_inputs,
        artifact_output_policy=artifact_output_policy,
        runtime_callable_factory=runtime_callable_factory,
    )

    def decorator(func: _F) -> _F:
        spec.validate_callable_signature(func)
        namespace = vars(func)
        if not isinstance(namespace, MutableMapping):
            raise TypeError(f"{func!r} does not expose a mutable metadata namespace.")
        namespace[FunctionContractAttribute.runtime_adapter] = spec
        add_parameter_exclusions(func, parameter_name)
        return func

    return decorator

class OptionalKeywordRuntimeParameter(KeywordRuntimeParameter):
    """Runtime-owned keyword-only parameter defaulting to ``None``."""

    parameter_default = None

class SliceIndexRuntimeParameter(OptionalKeywordRuntimeParameter):
    """Runtime-supplied pure-2D plane index parameter."""

    parameter_name = "slice_index"
    annotation_type = int | None

class RuntimePlaneAxisValueProjectionParameter(OptionalKeywordRuntimeParameter):
    """Runtime-supplied exact image plane-axis projection."""

    parameter_name = "runtime_plane_projection"
    annotation_type = RuntimePlaneAxisValueProjection | None

@dataclass(frozen=True, kw_only=True)
class RuntimeCallableBatchRequestFields:
    """Shared callable and keyword arguments for runtime batch execution requests."""

    func: Callable[..., object]
    kwargs: Mapping[str, object]

@dataclass(frozen=True, kw_only=True)
class RuntimeBatchInvocationRequest(
    RuntimeCallableBatchRequestFields,
    RuntimeImageExecutionContext,
):
    """One invocation inside a nominal runtime batch."""

    image: object
    batch_index: int
    batch_count: int
    semantic_group_key: tuple[Hashable, ...] | None = None

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "kwargs",
            MappingProxyType(
                {
                    **runtime_callable_defaults(self.func),
                    **dict(self.kwargs),
                }
            ),
        )

    def supports_natural_pure2d_batch(self) -> bool:
        """Whether a natural-execution pure-2D request needs no plane slicer."""
        return (
            self.plane_projection is None
            or self.plane_projection.allows_natural_pure2d_batch()
        )

    def batch_executor_request(
        self, *, processing_contract: type[ProcessingContract],
    ) -> RuntimeBatchInvocationRequest | None:
        """Return a request projected into the batch executor's image domain.

        A batch executor may inspect image pixels before it delegates the actual
        call, so it must see the same image domain as the callable. The
        contract decides whether the request already occupies that domain; the
        execution mode projects it there, or returns ``None`` to leave it to
        the ordinary contract executor.
        """

        if not processing_contract.supports_measurement_image_batch(self):
            return None
        return self.execution_mode.batch_request(self)

    def handle_object_intensity_prepared_labels_for_batch_group(self, ObjectIntensityMeasurementContext, ObjectIntensityPreparedLabels):
        """Dispatch behavior for _object_intensity_prepared_labels_for_batch_group."""
        return None

    def handle_object_label_context(self, label_payload):
        """Dispatch behavior for object_label_context."""
        return label_payload

@dataclass(frozen=True, kw_only=True)
class RuntimeArtifactPartitionBatchRequest(RuntimeCallableBatchRequestFields):
    """Parent-admitted artifact batch mapped through existing worker resources.

    The declared executor owns partition eligibility and global reductions.
    ExecutingContext stays in the parent and is never part of worker requests.
    """

    artifact_batch: RuntimeArtifactBatch
    runtime_context: ExecutingContext | None
    map_partition_invocations: Callable[
        [Callable[[object], object], Sequence[object]], tuple[object, ...]
    ]

    @classmethod
    def from_contract(
        cls,
        contract: CallableContract,
        *,
        artifact_batch: RuntimeArtifactBatch,
        kwargs: Mapping[str, object],
        runtime_context: ExecutingContext | None,
        map_partition_invocations: Callable[
            [Callable[[object], object], Sequence[object]], tuple[object, ...]
        ],
    ) -> RuntimeArtifactPartitionBatchRequest:
        """Bind the raw plate ABI through the existing wrapper-control owner.

        Plate wrappers project Enableable controls before invoking their raw
        processing function. Partition executors enter that same raw boundary;
        compiler admission continues to own whether the invocation is enabled.
        """
        import inspect

        from python_introspect import Enableable

        raw_callable = contract.resolve_raw_runtime_callable()
        filtered_kwargs = Enableable.without_parameter(kwargs)
        signature = contract.raw_runtime_signature
        parameters = (
            inspect.signature(raw_callable) if signature is None else signature
        ).parameters
        if any(
            p.kind is inspect.Parameter.VAR_KEYWORD for p in parameters.values()
        ):
            kwargs = dict(filtered_kwargs)
        else:
            kwargs = {
                name: value
                for name, value in filtered_kwargs.items()
                if name in parameters
            }
        return cls(
            func=raw_callable,
            artifact_batch=artifact_batch,
            kwargs=kwargs,
            runtime_context=runtime_context,
            map_partition_invocations=map_partition_invocations,
        )

    def for_request_partitioned_spreadsheet_export(self, image_numbers, bundle) -> None:
        """Handle request presence for _partitioned_spreadsheet_export."""
        if self.runtime_context is not None:
            image_numbers.observe_export_paths(self.runtime_context, tuple(bundle))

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
