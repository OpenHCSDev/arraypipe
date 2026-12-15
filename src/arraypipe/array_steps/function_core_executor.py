from __future__ import annotations

import logging
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, replace
from typing import Mapping, Sequence, cast

from arraypipe.artifact_store.runtime_artifact_batch import replace_runtime_artifact_payload
from arraypipe.artifact_store.runtime_artifact_records import RuntimeArtifactLocation
from arraypipe.artifact_store.runtime_artifact_values import RuntimeValue
from arraypipe.payload.image_payload_artifact_ops import (
    contextualize_artifact_output_from_projector,
    normalize_output_from_projector,
)
from arraypipe.artifacts.kinds import ArtifactType
from arraypipe.artifacts.payloads import NO_MAIN_FLOW_OUTPUT, NoMainFlowOutput
from arraypipe.artifacts.plans import (
    MAIN_FLOW,
    ArtifactInputPlan,
    ArtifactOutputPlan,
    ArtifactSpecRef,
)
from arraypipe.axes.component_group_scope import (
    RuntimeExecutionAxisScope,
    RuntimeFixedComponentValues,
)
from arraypipe.array_callable.function_pattern_syntax import (
    InvocationArtifactInputProjectionKey,
)
from arraypipe.array_callable.function_patterns import (
    CompiledFunctionInvocation,
    InvocationArtifactInputEdgePlan,
)
from arraypipe.array_callable.runtime_adapter_request import RuntimeAdapterRequest
from arraypipe.context.processing_context import ExecutingContext
from arraypipe.debug.debug_event_sinks import (
    NoOpDebugEventSink,
    debug_event_sink_from_context,
)
from arraypipe.debug.debug_artifacts import DebugArtifactRefProjection
from arraypipe.debug.debug_runtime import DebugBoundary, DebugEvent, DebugEventSink
from arraypipe.debug.debug_types import DebugCursor, DebugInvocationParameter
from arraypipe.payload.aligned_image_output_bundle import ImageOutputBundle
from arraypipe.payload.aligned_image_slice_context import AlignedImageSliceContext
from arraypipe.payload.runtime_array_values import RuntimeArrayData
from arraypipe.payload.runtime_image_values import ImagePayload, ImagePayloadMetadata
from arraypipe.payload.runtime_output_matching import split_runtime_output
from arraypipe.payload.runtime_plane_projection import (
    RuntimePlaneAxisProjector,
    RuntimePlaneProjection,
    RuntimeSliceProjectionDeclarationError,
    owned_runtime_value,
)
from arraypipe.payload.runtime_profile import RuntimeProfileLogger
from arraypipe.dataset_sources.source_binding_plans import CompiledSourceBindingPlan
from arraypipe.dataset_sources.source_matching import with_source_component_metadata
from arraypipe.source.source_universe_requests import SourceUniverseRequest
from arraypipe.array_steps.function_runtime import (
    ArtifactInputPlans,
    RuntimeCallableArgument,
    RuntimeFunctionOutput,
    RuntimePayload,
)
from arraypipe.array_steps.pattern_group_scope import (
    ArtifactOutputPlans,
    PatternGroupExecutionScope,
)
from polystore.constants import Backend

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True, kw_only=True)
class PatternGroupLoadRequest(PatternGroupExecutionScope, ABC):
    """Nominal contract for a pattern-group execution request loading a cohort."""

    component_index: int

    @abstractmethod
    def loaded_plane_count(
        self,
        matching_files: Sequence[str],
        payload: ImagePayload,
    ) -> int: ...

    @abstractmethod
    def loaded_fixed_component_values(
        self,
        payload: ImagePayload,
    ) -> RuntimeFixedComponentValues: ...


@dataclass(frozen=True, kw_only=True)
class FunctionRuntimeProjectionFields:
    """Shared artifact output plans and runtime plane projection."""

    __slots__ = ()

    artifact_outputs: ArtifactOutputPlans
    plane_projection: RuntimePlaneProjection


@dataclass(frozen=True, slots=True, kw_only=True)
class PatternGroupData(FunctionRuntimeProjectionFields, PatternGroupExecutionScope):
    """Complete loaded cohort and its original execution coordinates."""

    artifact_inputs: Mapping[ArtifactSpecRef, ArtifactInputPlan]
    component_index: int
    matching_files: list[str]
    main_data_stack: ImagePayload

    @classmethod
    def from_loaded_group(
        cls,
        request: PatternGroupLoadRequest,
        matching_files: list[str],
        main_data_stack: ImagePayload,
    ) -> PatternGroupData:
        ArtifactInputPlan.require_exact_map(
            request.execution_plan.artifact_inputs,
            boundary="Component artifact input",
        )
        artifact_inputs = dict(request.execution_plan.artifact_inputs)
        artifact_outputs = request.selected_artifact_output_plans()
        logger.debug(
            "Selected artifact outputs for component %s: %s",
            request.component_key,
            artifact_outputs,
        )
        return cls(
            matching_files=matching_files,
            main_data_stack=main_data_stack,
            context=request.context,
            execution_plan=request.execution_plan,
            compiled_group=request.compiled_group,
            artifact_inputs=artifact_inputs,
            artifact_outputs=artifact_outputs,
            component_index=request.component_index,
            plane_projection=RuntimePlaneProjection.stack(
                request.loaded_plane_count(
                    matching_files,
                    main_data_stack,
                )
            ),
            component_value=request.component_value,
            fixed_component_values=request.loaded_fixed_component_values(
                main_data_stack
            ),
        )

    def require_invocations(self) -> None:
        if self.compiled_group.invocations:
            return
        raise ValueError(
            f"Compiled function group {self.compiled_group.group_key} has no invocations."
        )

    def execute_chain(self) -> ImagePayload | NoMainFlowOutput:
        self.require_invocations()
        current_stack: ImagePayload = self.main_data_stack
        current_memory_type = self.execution_plan.require_input_memory_type()
        debug_sink = debug_event_sink_from_context(self.context)
        declared_source_bindings = self.execution_plan.source_binding_plan
        for invocation in self.compiled_group.invocations:
            executor = FunctionCoreExecutor.from_group_invocation(
                self,
                invocation,
                main_data_arg=current_stack,
                source_memory_type=current_memory_type,
                declared_source_bindings=declared_source_bindings,
            )
            if executor is None:
                continue
            if debug_sink.should_skip_invocation(executor.debug_cursor()):
                continue

            invocation_started_at = time.perf_counter()
            try:
                # A function's main output enters the payload family here.
                next_stack = owned_runtime_value(
                    executor.execute(
                        debug_sink=debug_sink,
                    )
                )
            except Exception as exc:
                debug_sink.record_exception(executor, exc)
                raise
            invocation_seconds = time.perf_counter() - invocation_started_at
            if debug_sink.record_after_invocation(executor, invocation_seconds):
                break
            RuntimeProfileLogger.log(
                logger,
                "invocation_total",
                invocation_seconds,
                function=invocation.key.function_name,
                group=invocation.key.group_key,
                position=invocation.key.position,
            )
            if next_stack is NO_MAIN_FLOW_OUTPUT:
                return NO_MAIN_FLOW_OUTPUT
            current_stack = cast(ImagePayload, next_stack)
            current_memory_type = (
                executor.invocation.contract.output_memory_type or current_memory_type
            )
        if self.compiled_group.preserves_input_main_flow() and all(
            invocation.contract.artifact_output_policy.records_outputs
            for invocation in self.compiled_group.invocations
        ):
            return NoMainFlowOutput()
        return current_stack


def _save_artifact_value(
    context: ExecutingContext,
    output_plan: ArtifactOutputPlan,
    value: RuntimePayload,
    source_payload: RuntimePayload,
    *,
    execution_scope: RuntimeExecutionAxisScope,
    group_key: str | None = None,
    plane_projector: RuntimePlaneAxisProjector,
    materialization_source_metadata: ImagePayloadMetadata | None = None,
) -> RuntimePayload:
    """Validate and save one planned artifact value to the memory VFS."""
    resolved_output_plan = (
        output_plan.for_ungrouped_invocation()
        if group_key is None
        else output_plan.for_invocation_group(group_key)
    )
    vfs_path = resolved_output_plan.path
    runtime_value = normalize_output_from_projector(
        resolved_output_plan,
        value,
        source_payload=source_payload,
        plane_projector=plane_projector,
        execution_scope=execution_scope,
        materialization_source_metadata=materialization_source_metadata,
    )

    location = RuntimeArtifactLocation(
        path=vfs_path,
        backend=Backend.MEMORY.value,
    )
    runtime_value_store = context.runtime_value_store
    runtime_value_store.replace(
        runtime_value,
        path=location.path,
        backend=location.backend,
    )
    replace_runtime_artifact_payload(
        context.filemanager,
        runtime_value.data,
        location,
    )
    return runtime_value.data


_NOOP_DEBUG_EVENT_SINK = NoOpDebugEventSink()


@dataclass(frozen=True, slots=True)
class _InvocationCallKwargs:
    """Mutable callable-invocation kwargs bound to one FunctionCoreExecutor."""

    executor: FunctionCoreExecutor
    final_kwargs: dict[str, RuntimeCallableArgument]

    def load_artifact_inputs(
        self,
        source_payload: RuntimePayload,
    ) -> dict[ArtifactSpecRef, RuntimePayload]:
        if not self.executor.should_load_artifact_inputs():
            return {}
        logger.info(
            "Artifact inputs for %s: %s",
            self.executor.invocation.contract.function_name,
            self.executor.artifact_inputs,
        )
        loaded_artifact_payloads: dict[ArtifactSpecRef, RuntimePayload] = {}
        parameter_values: dict[str, list[RuntimeValue]] = {}
        for input_plan in self.executor.artifact_inputs.values():
            parameter_name = input_plan.spec.parameter_name
            if not input_plan.requires_callable_binding():
                continue
            if parameter_name is None:
                raise ValueError(
                    f"Compiled invocation {self.executor.invocation.key!r} runtime-loaded input "
                    f"edge {input_plan.key!r} has no callable parameter."
                )
            artifact_ref = input_plan.spec.ref()
            projected_values = cast(
                tuple[RuntimeValue, ...],
                input_plan.load_projected_values(
                    self.executor,
                    source_payload,
                    make_runtime_value=lambda spec, payload: RuntimeValue.from_spec(
                        spec,
                        payload,
                        execution_scope=self.executor.group_data.axis_scope,
                    ),
                ),
            )
            loaded_value = RuntimeValue.compose(projected_values)
            loaded_artifact_payloads[artifact_ref] = loaded_value
            parameter_values.setdefault(parameter_name, []).extend(projected_values)
        for parameter_name, bound_values in parameter_values.items():
            self.final_kwargs[parameter_name] = RuntimeValue.compose(
                tuple(bound_values)
            )
        return loaded_artifact_payloads

    def bind_runtime_owned_parameters(self) -> None:
        context_parameter_name = (
            self.executor.invocation.contract.runtime_context_parameter
        )
        if context_parameter_name is not None:
            self.final_kwargs[context_parameter_name] = (
                self.executor.group_data.context
            )

    def bind_runtime_adapter(self, source_payload: RuntimePayload) -> None:
        runtime_adapter = self.executor.invocation.contract.runtime_adapter
        if runtime_adapter is None:
            return
        adapter_parameter = self.executor.invocation.adapter_parameter_name
        if not adapter_parameter:
            raise ValueError(
                f"Runtime adapter for {self.executor.invocation.contract.function_name!r} "
                "has no adapter parameter name."
            )
        adapter_started_at = time.perf_counter()
        self.final_kwargs[adapter_parameter] = cast(
            RuntimeCallableArgument,
            runtime_adapter.factory(
                self.executor.runtime_adapter_request(source_payload)
            ),
        )
        RuntimeProfileLogger.log(
            logger,
            "runtime_adapter_factory",
            time.perf_counter() - adapter_started_at,
            function=self.executor.invocation.contract.function_name,
            adapter=adapter_parameter,
        )


@dataclass(frozen=True, slots=True, kw_only=True)
class FunctionCoreExecutor(FunctionRuntimeProjectionFields):
    """Execute one scoped callable invocation and route declared artifact I/O."""

    group_data: PatternGroupData
    invocation: CompiledFunctionInvocation
    artifact_inputs: Mapping[
        InvocationArtifactInputProjectionKey, InvocationArtifactInputEdgePlan
    ]
    group_key: str | None
    main_data_arg: RuntimeArrayData
    source_memory_type: str

    @classmethod
    def from_group_invocation(
        cls,
        group_data: PatternGroupData,
        invocation: CompiledFunctionInvocation,
        *,
        main_data_arg: RuntimeArrayData,
        source_memory_type: str,
        declared_source_bindings: CompiledSourceBindingPlan,
    ) -> FunctionCoreExecutor | None:
        """Admit the selected compiled edges and outputs for this live invocation."""
        group_key = invocation.key.runtime_group_key(group_data.component_value)
        active_source_bindings = group_data.active_main_flow_source_binding_plan(
            main_data_arg
        )
        active_outputs = invocation.output_plans_for_component(
            group_data.execution_plan.execution_group_scope,
            group_data.component_key,
        )
        if active_outputs is None:
            return None
        inputs = {}
        for edge_key, edge in invocation.select_inputs(
            group_data.artifact_inputs,
            active_output_plans=active_outputs,
        ).items():
            if (
                edge.for_edge_from_group_invocation(declared_source_bindings, active_source_bindings)
            ):
                if not invocation.adapter_manages_artifact_inputs:
                    continue
                edge.require_main_flow_represented()
                edge = replace(edge, main_flow_projection=None)
            inputs[edge_key] = edge
        return cls(
            group_data=group_data,
            invocation=invocation,
            artifact_inputs=inputs,
            artifact_outputs=invocation.select_outputs(
                group_data.artifact_outputs,
                compiled_output_plans=active_outputs,
            ),
            group_key=group_key,
            plane_projection=group_data.plane_projection,
            main_data_arg=main_data_arg,
            source_memory_type=source_memory_type,
        )

    def runtime_adapter_request(
        self,
        source_payload: RuntimePayload,
    ) -> RuntimeAdapterRequest:
        return RuntimeAdapterRequest(
            context=self.group_data.context,
            callable_contract=self.invocation.contract,
            artifact_inputs=self.artifact_inputs,
            artifact_outputs=self.artifact_outputs,
            group_key=self.group_key,
            plane_projection=self.plane_projection,
            source_payload=source_payload,
            source_binding_plan=self.group_data.source_binding_plan,
            axis_scope=self.group_data.axis_scope,
            variable_components=tuple(
                self.group_data.execution_plan.variable_components or ()
            ),
            execution_scope=self,
        )

    def loaded_source_artifact_payload(
        self,
        request: RuntimeAdapterRequest,
        edge: InvocationArtifactInputEdgePlan,
    ) -> RuntimePayload | None:
        """Reuse a proved original primary cohort before its first callable.

        Main-flow projection declares a source role, not pixel origin. Only the
        initial invocation of a pipeline-start load owns pristine original pixels;
        later calls may have mutated the shared loaded array in place. This is
        an input-admission operation; post-call source reads use the origin owner.
        Compiled input declarations remain stable for the lifetime of a loaded
        cohort; independently changed request declarations must still match them.
        """
        binding = request.source_binding_plan.binding_for_artifact_ref(edge.spec.ref())
        if binding is None or self.invocation.key.position != 0:
            return None
        return self.group_data.execution_plan.main_input_dependency.answer_uses_pipeline_start_anchors(binding, request, self, edge, SourceUniverseRequest)

    def declared_source_payload(
        self,
        source_ref: ArtifactSpecRef,
        primary_source_payload: RuntimePayload,
        *,
        loaded_artifact_payloads: Mapping[ArtifactSpecRef, RuntimePayload],
        request: RuntimeAdapterRequest | None = None,
    ) -> RuntimePayload:
        input_spec = self.invocation.contract.artifact_inputs.by_ref(source_ref)
        if input_spec is None:
            raise ValueError(
                f"Invocation {self.invocation.key!r} does not declare source artifact "
                f"{source_ref!r}."
            )
        stored_payload = loaded_artifact_payloads.get(source_ref)
        source_binding_plan = (
            self.group_data.source_binding_plan
            if request is None else request.source_binding_plan
        )
        source_binding = source_binding_plan.binding_for_artifact_ref(source_ref)
        main_flow_edges = tuple(
            main_edge
            for edge in self.artifact_inputs.values()
            if edge.spec.ref() == source_ref
            for main_edge in edge.as_main_flow_edge_tuple()
        )
        uses_main_flow = bool(
            stored_payload is None and source_binding is None and main_flow_edges
        )
        resolved_origins = sum(
            (
                stored_payload is not None,
                source_binding is not None,
                uses_main_flow,
            )
        )
        if resolved_origins != 1:
            raise ValueError(
                f"Invocation {self.invocation.key!r} source artifact {source_ref!r} "
                "must resolve to exactly one compiled producer, source binding, or "
                f"main-flow input; resolved {resolved_origins}."
            )
        if stored_payload is not None:
            return stored_payload
        if source_binding is not None:
            return cast(
                RuntimePayload,
                (
                    self.runtime_adapter_request(primary_source_payload)
                    if request is None else request
                ).source_artifact_payload(source_ref),
            )
        if len(main_flow_edges) != 1:
            raise ValueError(
                f"Invocation {self.invocation.key!r} source artifact {source_ref!r} "
                "must resolve through exactly one selected main-flow input edge; "
                f"resolved {len(main_flow_edges)}."
            )
        main_flow_projection = main_flow_edges[0].main_flow_projection
        if main_flow_projection is None:
            raise ValueError(
                f"Invocation {self.invocation.key!r} source artifact {source_ref!r} "
                "consumes main flow without a compiled projection."
            )
        return main_flow_projection.project_payload(primary_source_payload, source_ref.name)

    def should_load_artifact_inputs(self) -> bool:
        return bool(
            any(
                edge.requires_callable_binding()
                for edge in self.artifact_inputs.values()
            )
            and not self.invocation.adapter_manages_artifact_inputs
        )

    def load_artifact_input(
        self,
        arg_name: str,
        edge_plan: InvocationArtifactInputEdgePlan,
    ) -> tuple[RuntimeValue, ...]:
        storage_plan = edge_plan.storage_plan
        if storage_plan is None:
            raise ValueError("Artifact input loading requires a storage-backed edge.")
        logger.info(
            "Loading artifact input '%s' from path '%s' (memory backend)",
            arg_name,
            storage_plan.path,
        )
        load_started_at = time.perf_counter()
        try:
            loaded_values = self.group_data.runtime_artifact_input(
                edge_plan
            ).projected_values(self.group_data.context.runtime_value_store)
        except Exception as exc:
            logger.error(
                "Failed to load artifact input '%s' from '%s': %s",
                arg_name,
                storage_plan.path,
                exc,
                exc_info=True,
            )
            raise
        RuntimeProfileLogger.log(
            logger,
            "artifact_input_load",
            time.perf_counter() - load_started_at,
            function=self.invocation.contract.function_name,
            artifact=arg_name,
            artifact_type=storage_plan.artifact_type.value,
        )
        return loaded_values

    def debug_cursor(self) -> DebugCursor:
        return DebugCursor.from_invocation(
            step_index=self.group_data.execution_plan.step_index,
            step_scope_id=self.group_data.execution_plan.step_scope_id,
            invocation=self.invocation,
            pattern_group_identity=str(self.group_data.component_index),
        )

    def debug_artifacts(
        self,
        artifact_plans: ArtifactInputPlans | ArtifactOutputPlans,
        artifact_values: Mapping[ArtifactSpecRef, object] | None = None,
    ) -> DebugArtifactRefProjection:
        return DebugArtifactRefProjection.from_artifact_plans(
            artifact_plans=artifact_plans,
            cursor=self.debug_cursor(),
            artifact_values=artifact_values,
        )

    def debug_event(
        self,
        event_type: type[DebugBoundary],
        *,
        timing_seconds: float | None = None,
        invocation_parameters: tuple[DebugInvocationParameter, ...] = (),
        input_artifact_values: Mapping[ArtifactSpecRef, object] | None = None,
    ) -> DebugEvent:
        return DebugEvent.for_invocation(
            event_type=event_type,
            cursor=self.debug_cursor(),
            step_name=self.group_data.execution_plan.step_name,
            callable_name=self.invocation.key.function_name,
            axis_id=self.group_data.execution_plan.axis_id,
            input_artifacts=self.debug_artifacts(
                InvocationArtifactInputEdgePlan.storage_plans_by_ref(
                    self.artifact_inputs.values()
                ),
                input_artifact_values,
            ),
            output_artifacts=self.debug_artifacts(self.artifact_outputs),
            timing_seconds=timing_seconds,
            invocation_parameters=invocation_parameters,
        )

    def debug_exception_event(self, exception: Exception) -> DebugEvent:
        return DebugEvent.for_exception(
            cursor=self.debug_cursor(),
            step_name=self.group_data.execution_plan.step_name,
            callable_name=self.invocation.key.function_name,
            axis_id=self.group_data.execution_plan.axis_id,
            input_artifacts=self.debug_artifacts(
                InvocationArtifactInputEdgePlan.storage_plans_by_ref(
                    self.artifact_inputs.values()
                ),
            ),
            output_artifacts=self.debug_artifacts(self.artifact_outputs),
            exception=exception,
        )

    def execute(
        self,
        *,
        debug_sink: DebugEventSink = _NOOP_DEBUG_EVENT_SINK,
    ) -> RuntimePayload | NoMainFlowOutput:
        source_payload = cast(
            RuntimePayload,
            self.invocation.convert_input(
                self.main_data_arg,
                self.source_memory_type,
            ),
        )
        main_data_arg = cast(
            RuntimeCallableArgument,
            self.invocation.main_flow_call_argument(source_payload),
        )
        call_kwargs = _InvocationCallKwargs(
            executor=self,
            final_kwargs=dict(self.invocation.runtime_kwargs),
        )
        loaded_artifact_payloads = call_kwargs.load_artifact_inputs(source_payload)
        call_kwargs.bind_runtime_owned_parameters()
        call_kwargs.bind_runtime_adapter(source_payload)
        raw_output = self.invoke(
            main_data_arg,
            call_kwargs.final_kwargs,
            loaded_artifact_payloads=loaded_artifact_payloads,
            debug_sink=debug_sink,
        )
        return self.save_artifact_outputs(
            raw_output,
            source_payload,
            loaded_artifact_payloads=loaded_artifact_payloads,
        )

    def execution_group_source_payload(
        self,
        source_payload: RuntimePayload,
    ) -> RuntimePayload:
        """Return source payload metadata carrying the current grouped identity."""
        component = self.group_data.execution_plan.execution_group_scope.component
        if component is None or self.group_key is None:
            return source_payload
        image_payload = ImagePayload.of(source_payload)
        metadata = image_payload.metadata
        component_metadata = metadata.source_provenance.source_component_metadata or {}
        component_metadata = with_source_component_metadata(
            component_metadata,
            component,
            self.group_key,
        )
        return metadata.with_source_component_metadata(component_metadata).attach_to(
            image_payload
        )

    def invoke(
        self,
        main_data_arg: RuntimeCallableArgument,
        final_kwargs: dict[str, RuntimeCallableArgument],
        *,
        loaded_artifact_payloads: Mapping[ArtifactSpecRef, RuntimePayload],
        debug_sink: DebugEventSink,
    ) -> RuntimeFunctionOutput:
        logger.info("Executing function: %s", self.invocation.contract.function_name)
        func_callable = self.invocation.runtime_callable
        contract = self.invocation.contract
        primary_parameter = self.invocation.primary_input_parameter_name
        plane_projector: RuntimePlaneAxisProjector = self.plane_projection
        runtime_adapter = self.invocation.contract.runtime_adapter
        if runtime_adapter is not None:
            adapter_parameter = self.invocation.adapter_parameter_name
            if not adapter_parameter:
                raise ValueError(
                    f"Runtime adapter for {self.invocation.contract.function_name!r} "
                    "has no adapter parameter name."
                )
            plane_projector = runtime_adapter.plane_projector_for(
                final_kwargs[adapter_parameter],
                plane_projector,
            )
        debug_sink.record_before_invocation(
            self,
            main_data_arg,
            final_kwargs,
            loaded_artifact_payloads=loaded_artifact_payloads,
            plane_projector=plane_projector,
        )
        call_started_at = time.perf_counter()
        try:
            with self.invocation.execution_device_scope():
                raw_output = func_callable(
                    main_data_arg,
                    **final_kwargs,
                )
        except RuntimeSliceProjectionDeclarationError as exc:
            bound_parameters = dict(final_kwargs)
            if primary_parameter is not None:
                bound_parameters[primary_parameter] = main_data_arg
            cursor = self.debug_cursor()
            invocation_parameters = DebugInvocationParameter.from_kwargs(
                bound_parameters,
                plane_projector=plane_projector,
            )
            selected_plane = plane_projector.runtime_slice_plane_index()
            selected_plane_status = (
                "preserved_stack" if selected_plane is None else str(selected_plane)
            )
            artifact_refs = (
                *(edge.spec.ref() for edge in tuple(self.artifact_inputs.values())),
                *self.artifact_outputs,
            )
            raise type(exc)(
                f"{exc} Invocation boundary: step_index={cursor.step_index}; "
                f"step_name={self.group_data.execution_plan.step_name!r}; "
                f"function_invocation_key={self.invocation.key!r}; "
                f"module={contract.module_name!r}; "
                f"callable={contract.function_name!r}; "
                f"artifact_spec_refs={artifact_refs!r}; "
                f"kwarg_names={tuple(sorted(final_kwargs))!r}; "
                f"nominal_values={tuple((parameter.name, parameter.value_repr) for parameter in invocation_parameters)!r}; "
                f"selected_runtime_plane={selected_plane_status}; "
                "execution_axis_cardinality="
                f"{plane_projector.runtime_slice_axis_size()!r}; "
                "image_payload_execution_mode="
                f"{getattr(contract.runtime_image_execution_mode, '__name__', None)}; "
                "processing_contract="
                f"{getattr(contract.processing_contract, '__name__', None)}."
            ) from exc
        RuntimeProfileLogger.log(
            logger,
            "function_call",
            time.perf_counter() - call_started_at,
            function=self.invocation.contract.function_name,
        )
        return raw_output

    def save_artifact_outputs(
        self,
        raw_output: RuntimeFunctionOutput,
        source_payload: RuntimePayload,
        *,
        loaded_artifact_payloads: Mapping[ArtifactSpecRef, RuntimePayload],
    ) -> RuntimePayload | NoMainFlowOutput:
        """Save declared outputs and qualify unsaved canonical returns afterward."""
        if self.invocation.adapter_records_artifact_outputs:
            return self.save_module_recorded_output(raw_output)
        output_plans = tuple(self.artifact_outputs.values())
        declared_specs = self.invocation.contract.artifact_outputs
        if not declared_specs:
            if isinstance(raw_output, tuple):
                raise TypeError(
                    "Tuple returns require declared special-output slots; multiple "
                    "main-flow images must be packed as AlignedImageStack."
                )
            main_output = raw_output
        else:
            _returned_values, matched_outputs = (
                self.invocation.contract.resolve_returned_plan_values(
                    raw_output,
                    output_plans,
                )
            )
            saved_values = {
                output_plan.ref(): self.save_artifact_output(
                    output_plan.name,
                    output_plan,
                    output_value,
                    source_payload,
                    loaded_artifact_payloads=loaded_artifact_payloads,
                )
                for output_plan, _output_spec, output_value in matched_outputs
            }
            canonical_refs = self.invocation.contract.canonical_return_output_refs
            main_outputs = tuple(
                (output_plan, output_spec, saved_values[output_plan.ref()])
                for output_plan, output_spec, _output_value in matched_outputs
                if output_plan.ref() in canonical_refs
            )
            if main_outputs:
                # These values already own their declared source transformation.
                # Reapplying the input context would restore consumed planes.
                output_values = tuple(
                    output_value
                    for _output_plan, _output_spec, output_value in main_outputs
                )
                if len(output_values) == 1:
                    return output_values[0]
                return ImageOutputBundle(
                    output_values,
                    AlignedImageSliceContext.main_flow_for_output_plans(
                        tuple(
                            output_plan
                            for output_plan, _output_spec, _output_value in main_outputs
                        )
                    ),
                )
            main_output = split_runtime_output(raw_output)[0]
        if main_output is NO_MAIN_FLOW_OUTPUT:
            return main_output
        output_source_payload = self.invocation.main_flow_output_source_payload(
            self.execution_group_source_payload(source_payload)
        )
        return cast(
            RuntimePayload,
            contextualize_artifact_output_from_projector(
                ArtifactType.default_primary_plane_type(),
                output_source_payload,
                main_output,
                MAIN_FLOW,
                self.plane_projection,
            ),
        )

    def save_module_recorded_output(
        self,
        raw_output: RuntimeFunctionOutput,
    ) -> RuntimePayload | NoMainFlowOutput:
        """Return the main-flow value from a module that records outputs internally."""
        if raw_output is NO_MAIN_FLOW_OUTPUT:
            return raw_output
        if isinstance(raw_output, tuple):
            raise TypeError(
                "Module artifact contracts with runtime adapters record declared "
                "outputs internally; they must return one main-flow payload, not a "
                "tuple of artifact values."
            )
        return raw_output

    def save_artifact_output(
        self,
        output_key: str,
        output_plan: ArtifactOutputPlan,
        value: RuntimePayload,
        source_payload: RuntimePayload,
        *,
        loaded_artifact_payloads: Mapping[ArtifactSpecRef, RuntimePayload],
    ) -> RuntimePayload:
        logger.info(
            "Saving artifact output '%s' to VFS path '%s' (memory backend)",
            output_key,
            output_plan.path,
        )
        save_started_at = time.perf_counter()
        artifact_source_payload = self.artifact_output_source_payload(
            output_plan,
            source_payload,
            loaded_artifact_payloads=loaded_artifact_payloads,
        )
        output_source_payload = cast(
            RuntimePayload,
            self.invocation.main_flow_output_source_payload(
                self.execution_group_source_payload(artifact_source_payload)
            ),
        )
        materialization_source_metadata = None
        materialization_source_ref = output_plan.materialization_source()
        if (
            materialization_source_ref is not None
            and materialization_source_ref != output_plan.source_context_source()
        ):
            materialization_source_payload = self.declared_source_payload(
                materialization_source_ref,
                source_payload,
                loaded_artifact_payloads=loaded_artifact_payloads,
            )
            materialization_source_metadata = cast(
                ImagePayload,
                materialization_source_payload,
            ).metadata
        saved_value = _save_artifact_value(
            self.group_data.context,
            output_plan,
            value,
            output_source_payload,
            execution_scope=self.group_data.axis_scope,
            group_key=self.group_key,
            materialization_source_metadata=materialization_source_metadata,
            plane_projector=self.plane_projection,
        )
        RuntimeProfileLogger.log(
            logger,
            "artifact_output_save",
            time.perf_counter() - save_started_at,
            function=self.invocation.contract.function_name,
            artifact=output_key,
            artifact_type=output_plan.artifact_type.value,
        )
        return saved_value

    def artifact_output_source_payload(
        self,
        output_plan: ArtifactOutputPlan,
        primary_source_payload: RuntimePayload,
        *,
        loaded_artifact_payloads: Mapping[ArtifactSpecRef, RuntimePayload],
    ) -> RuntimePayload:
        source_ref = output_plan.source_context_source()
        if source_ref is None:
            return primary_source_payload
        return self.declared_source_payload(
            source_ref,
            primary_source_payload,
            loaded_artifact_payloads=loaded_artifact_payloads,
        )
