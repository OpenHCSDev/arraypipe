"""Orchestrator-level multi-axis pipeline compilation coordination."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
import logging
from pathlib import Path
from typing import Dict, List, Optional, Union

import dill as pickle
from objectstate import ObjectState, ObjectStateRegistry, ScopeKey
from polystore.constants import Backend

from arraypipe.axes.axis_declarations import AxisFamily, GroupingDeclaration
from arraypipe.axes.axis_filter import (
    StepAxisFilterMap,
    StepAxisFilterResolution,
    StepAxisFilterSet,
)
from arraypipe.array_callable.function_step_transport import reference_pipeline_in_place
from arraypipe.config.pipeline_config import (
    CompilationDebugConfig,
    GlobalPipelineConfig,
    VFSConfig,
)
from arraypipe.config.streaming_config_base import PartitionFilterConfig
from arraypipe.context.processing_context import CompiledContext, CompilingContext
from arraypipe.dataset_sources.source import DatasetSource
from arraypipe.debug.debug_execution_policies import (
    DebugExecutionPolicy,
    NoOpDebugExecutionPolicy,
)
from arraypipe.array_pipeline.compiled_execution import (
    CompiledExecutionBundle,
    CompiledRuntimeEnvironmentPlan,
)
from arraypipe.execution.orchestrator_states import (
    OrchestratorCompiled,
    OrchestratorCompileFailed,
    OrchestratorState,
)
from arraypipe.util.vfs_protocol import FileManagerLike
from arraypipe.array_pipeline.compilation_session import (
    CompilationDatasetScope,
    CompilationPathResolver,
    CompilationSession,
    resolve_declared_dataclass_paths,
)
from arraypipe.pipeline.compile_validators import PipelineCompileValidator
from arraypipe.array_pipeline.compiler import PipelineCompiler
from arraypipe.pipeline.materialization_flag_planner import (
    DatasetInputSourceFields,
    MaterializationFlagPlanner,
)
from arraypipe.array_pipeline.resolved_pipeline_definition import ResolvedPipelineDefinition
from arraypipe.progress.types import (
    CompileProgressPhase,
    ProgressExecutionContext,
    RunningProgressStatus,
)
from arraypipe.dataset_sources.source_matching import SourceImageSetIdentityPolicy
from arraypipe.source.source_workspace_projection import (
    VirtualWorkspaceSourceProjection,
)
from arraypipe.source.workspace_source_projection_entries import (
    DEFAULT_SOURCE_PROJECTION_CACHE,
)
from arraypipe.steps.abstract import AbstractStep
from arraypipe.util.post_execute import PostExecuteHook


logger = logging.getLogger(__name__)

# Error messages for doctrinal violations
ERROR_ATTRIBUTE_DELETION_FAILED = (
    "Clause 66 Violation: Failed to delete attribute '{0}' from step '{1}'. "
    "All attributes must be stripped after planning."
)

ERROR_RESERVED_ATTRIBUTE = (
    "Clause 245 Violation: Step '{0}' has reserved attribute '{1}' that cannot be deleted. "
    "This indicates a design flaw in the step implementation."
)


def _class_defines_attribute(step_type: type, attr: str) -> bool:
    """Return true when the attribute is declared on the class hierarchy."""
    return any(attr in vars(cls) for cls in step_type.__mro__)


def _slot_names(step_type: type) -> frozenset[str]:
    """Collect slots declared on a class hierarchy without runtime probing."""
    slots: set[str] = set()
    for cls in step_type.__mro__:
        class_vars = vars(cls)
        if "__slots__" not in class_vars:
            continue
        raw_slots = class_vars["__slots__"]
        if isinstance(raw_slots, str):
            slots.add(raw_slots)
        else:
            slots.update(str(slot) for slot in raw_slots)
    return frozenset(slots)


def strip_step_attributes(
    steps: Sequence[AbstractStep],
    step_plans: Mapping[int, object] | None = None,
) -> None:
    """Strip all attributes from Step instances after planning."""
    if not steps:
        logger.warning("No steps provided to strip_step_attributes")
        return

    for step in steps:
        step_name = str(step.name)
        step_type = type(step)
        slot_names = _slot_names(step_type)
        attributes = set(vars(step).keys())
        logger.debug("Stripping %d attributes from step '%s': %s", len(attributes), step_name, attributes)

        for attr in list(attributes):
            try:
                delattr(step, attr)
            except (AttributeError, TypeError) as e:
                if _class_defines_attribute(step_type, attr) and not slot_names:
                    logger.debug("Skipping class attribute/method '%s' on step '%s'", attr, step_name)
                    continue
                if attr in slot_names:
                    raise RuntimeError(ERROR_RESERVED_ATTRIBUTE.format(step_name, attr)) from e
                raise ValueError(ERROR_ATTRIBUTE_DELETION_FAILED.format(attr, step_name)) from e

        remaining_attrs = set(vars(step).keys())
        if remaining_attrs:
            raise ValueError(
                f"Clause 66 Violation: Step '{step_name}' still has attributes after stripping: {remaining_attrs}. "
                "All attributes must be stripped after planning."
            )
        logger.info("Successfully stripped all attributes from step '%s'", step_name)


logger = logging.getLogger(__name__)


@dataclass(frozen=True, kw_only=True)
class InitializedOrchestratorInputs(DatasetInputSourceFields):
    """Validated initialized dataset paths and source handler for compilation."""

    dataset_root: Path


class CompilationOrchestratorPort(ABC):
    """Nominal orchestrator contract consumed by pipeline compilation coordination."""

    input_dir: Optional[Path]
    source_handler: Optional[DatasetSource]
    filemanager: FileManagerLike
    _state: type[OrchestratorState]

    @property
    @abstractmethod
    def dataset_root(self) -> Optional[Path]: ...

    @abstractmethod
    def require_initialized_inputs(self) -> InitializedOrchestratorInputs: ...

    @property
    @abstractmethod
    def pipeline_config(self) -> Optional[GlobalPipelineConfig]: ...

    @abstractmethod
    def is_initialized(self) -> bool: ...

    @abstractmethod
    def get_effective_config(
        self, *, for_serialization: bool = False
    ) -> GlobalPipelineConfig: ...

    @abstractmethod
    def get_component_keys(
        self,
        component: type[GroupingDeclaration],
        component_filter: Optional[List[Union[str, int]]] = None,
        *,
        resolved_config: GlobalPipelineConfig | None = None,
    ) -> List[str]: ...

    @abstractmethod
    def create_context(
        self, axis_id: str, *, resolved_config: GlobalPipelineConfig | None = None
    ) -> CompilingContext: ...

    @abstractmethod
    def source_workspace_projection(
        self, *, resolved_config: GlobalPipelineConfig | None = None
    ) -> VirtualWorkspaceSourceProjection: ...

    @abstractmethod
    def progress_context(self) -> ProgressExecutionContext: ...


def _step_scope_token(step: AbstractStep, step_index: int) -> str:
    """Return the existing step scope token when available."""
    token = step._scope_token
    if isinstance(token, str) and token:
        return token
    return f"step_{step_index}"


def _compiler_step_scope_id(
    compilation_scope: str,
    step: AbstractStep,
    step_index: int,
) -> str:
    """Build a compiler scope id that preserves stable step tokens."""
    return ScopeKey(compilation_scope).child(_step_scope_token(step, step_index))


def _compiler_pipeline_scope_id(
    dataset_root: str,
    pipeline_definition: Sequence[AbstractStep],
) -> str:
    """Build the compiler declaration scope for one submitted pipeline."""
    return ScopeKey.of(
        str(dataset_root), "pipeline", f"submission_{id(pipeline_definition):x}"
    )


def _refresh_function_objects_in_steps(pipeline_definition: List[AbstractStep]) -> None:
    """Refresh all function objects in pipeline steps for picklable transport."""
    reference_pipeline_in_place(pipeline_definition)


def _empty_compiled_bundle(
    pipeline_definition: list[AbstractStep],
    effective_config: GlobalPipelineConfig,
    is_zmq_execution: bool,
) -> CompiledExecutionBundle:
    return CompiledExecutionBundle.from_runtime_contexts(
        pipeline_definition=pipeline_definition,
        runtime_contexts={},
        worker_assignments={},
        runtime_environment=CompiledRuntimeEnvironmentPlan.from_global_config(
            effective_config,
            compiled_contexts={},
            server_mode=is_zmq_execution,
        ),
    )


def _available_partition_values(
    orchestrator: CompilationOrchestratorPort,
    resolved_config: GlobalPipelineConfig,
) -> Sequence[str]:
    return orchestrator.get_component_keys(
        AxisFamily.active().partition_axis(), resolved_config=resolved_config
    )


def _resolve_step_axis_filters(
    pipeline: ResolvedPipelineDefinition,
    context: CompilingContext,
    orchestrator: CompilationOrchestratorPort,
    global_config: GlobalPipelineConfig,
) -> None:
    """Resolve axis filters for steps with any PartitionFilterConfig instances."""
    available_axis_values = _available_partition_values(orchestrator, global_config)
    if not available_axis_values:
        logger.warning("No available axis values found for axis filter resolution")
        return

    for step_index, step in enumerate(pipeline.steps):
        step_filters: dict[type[PartitionFilterConfig], StepAxisFilterResolution] = {}
        for field_name, config in PartitionFilterConfig.active_fields_on(step):
            provenance = pipeline.step_provenance[step_index].get(
                f"{field_name}.partition_filter"
            )
            provenance_owner = provenance[1] if provenance is not None else None
            if (
                provenance_owner is not None
                and not config.accepts_partition_filter_provenance(provenance_owner)
            ):
                logger.debug(
                    "Ignoring %s.%s inherited from sibling policy %s",
                    type(config).__name__,
                    "partition_filter",
                    provenance_owner.__name__,
                )
                continue
            resolved_axis_values = config.resolve_values(available_axis_values)
            step_filters[type(config)] = StepAxisFilterResolution(
                resolved_axis_values=frozenset(
                    str(value) for value in resolved_axis_values
                ),
                filter_mode=config.partition_filter_mode,
                original_filter=config.partition_filter,
            )

        if step_filters:
            context.step_axis_filters[step_index] = StepAxisFilterSet(step_filters)

    total_filters = sum(len(filters) for filters in context.step_axis_filters.values())
    logger.debug(
        "Axis filter resolution complete. %s steps have axis filters, %s total filters.",
        len(context.step_axis_filters),
        total_filters,
    )


@dataclass(frozen=True)
class AxisCompilationRequest:
    """Authoritative context record for axis-level compilation fanout."""

    orchestrator: CompilationOrchestratorPort
    global_config: GlobalPipelineConfig
    pipeline: ResolvedPipelineDefinition
    path_resolver: CompilationPathResolver
    global_step_axis_filters: StepAxisFilterMap
    source_projections_by_axis: Mapping[str, VirtualWorkspaceSourceProjection]
    materialization_planner: MaterializationFlagPlanner
    enable_visualizer_override: bool
    is_zmq_execution: bool
    compile_validators: tuple[PipelineCompileValidator, ...] = ()

    def context_for(self, axis_id: str) -> CompilingContext:
        context = self.orchestrator.create_context(
            axis_id, resolved_config=self.global_config
        )
        context.source_image_set_identity_policy = (
            SourceImageSetIdentityPolicy.from_pipeline_config(self.global_config)
        )
        context.step_axis_filters = self.global_step_axis_filters
        context.post_execute_hooks = PostExecuteHook.bind_all(self.global_config)
        return context

    def initialize_axis_session(
        self,
        context: CompilingContext,
        metadata_writer: bool,
    ) -> CompilationSession:
        return PipelineCompiler.initialize_step_plans_for_context(
            context,
            self.pipeline,
            self.orchestrator,
            self.global_config,
            self.source_projections_by_axis[context.require_axis_id()],
            metadata_writer=metadata_writer,
            dataset_root=self.orchestrator.dataset_root,
            path_resolver=self.path_resolver,
            is_zmq_execution=self.is_zmq_execution,
            compile_validators=self.compile_validators,
        )


@dataclass(frozen=True, slots=True)
class PipelineCompilationCoordinator:
    """Coordinate multi-axis pipeline compilation for one orchestrator."""

    orchestrator: CompilationOrchestratorPort

    def validate_backend_compatibility(
        self,
        vfs_config: VFSConfig,
        inputs: InitializedOrchestratorInputs,
    ) -> None:
        """Validate configured read backend against source handler support."""
        configured_read_backend = vfs_config.read_backend
        if configured_read_backend is None:
            return
        read_backend = configured_read_backend.backend
        if read_backend is Backend.AUTO:
            return
        available_backends = inputs.source_handler.available_backends(
            inputs.input_dir
        )
        if read_backend not in available_backends:
            raise ValueError(
                f"{inputs.source_handler.source_name} does not support read_backend={read_backend.value}. "
                f"Supported backends for this dataset: {[b.value for b in available_backends]}. "
                "Update vfs_config.read_backend (or set it to 'auto') and recompile."
            )

    def _validate_compile_request(
        self, pipeline_definition: Sequence[AbstractStep]
    ) -> None:
        if not self.orchestrator.is_initialized():
            raise RuntimeError(
                "PipelineOrchestrator must be explicitly initialized before calling compile_pipelines()."
            )
        if pipeline_definition is None:
            raise ValueError(
                "A valid pipeline definition (List[AbstractStep]) must be provided."
            )

    def _configured_partition_values(
        self,
        effective_config: GlobalPipelineConfig,
    ) -> Optional[List[Union[str, int]]]:
        partition_filter_config = effective_config.require_section(
            PartitionFilterConfig
        )
        if not partition_filter_config.has_partition_filter:
            return None
        available_values = _available_partition_values(
            self.orchestrator, effective_config
        )
        resolved_values = partition_filter_config.resolve_values(available_values)
        logger.info(
            f"Partition filter: {partition_filter_config.partition_filter} "
            f"(mode={partition_filter_config.partition_filter_mode.name}) "
            f"→ {len(resolved_values)} partition values to process: {resolved_values}"
        )
        return list(resolved_values)

    def _resolve_pipeline_once(
        self, pipeline_definition: List[AbstractStep]
    ) -> ResolvedPipelineDefinition:
        """Admit submitted saved declarations without registering editor states."""
        if self.orchestrator.pipeline_config is None:
            raise RuntimeError("Missing pipeline config; cannot resolve pipeline.")
        compiler_scope = _compiler_pipeline_scope_id(
            str(self.orchestrator.dataset_root), pipeline_definition
        )
        ancestors = (
            *ObjectStateRegistry.get_ancestor_objects_with_scopes(
                compiler_scope, use_saved=True
            ),
            (compiler_scope, self.orchestrator.pipeline_config),
        )
        resolved_steps = []
        step_scopes = {}
        step_provenance = {}
        for index, step in enumerate(pipeline_definition):
            scope = _compiler_step_scope_id(compiler_scope, step, index)
            resolved_step, provenance = ObjectState.resolve_saved_object(
                step, scope_id=scope, ancestor_objects_with_scopes=ancestors
            )
            resolved_steps.append(resolved_step)
            step_scopes[index] = scope
            step_provenance[index] = provenance
        pipeline_definition[:] = resolved_steps
        _refresh_function_objects_in_steps(pipeline_definition)
        enabled_indices = [
            index for index, step in enumerate(pipeline_definition) if step.enabled
        ]
        pipeline_definition[:] = [
            pipeline_definition[index] for index in enabled_indices
        ]
        return ResolvedPipelineDefinition(
            steps=pipeline_definition,
            step_scope_ids={
                index: step_scopes[original_index]
                for index, original_index in enumerate(enabled_indices)
            },
            step_provenance={
                index: step_provenance[original_index]
                for index, original_index in enumerate(enabled_indices)
            },
        )

    def _resolve_global_step_axis_filters(
        self,
        pipeline: ResolvedPipelineDefinition,
        global_config: GlobalPipelineConfig,
    ) -> StepAxisFilterMap:
        temp_context = self.orchestrator.create_context(
            "temp", resolved_config=global_config
        )
        _resolve_step_axis_filters(
            pipeline,
            temp_context,
            self.orchestrator,
            global_config,
        )
        return temp_context.step_axis_filters

    def _emit_axis_compile_progress(
        self,
        axis_id: str,
        completed: int,
        total: int,
    ) -> None:
        self.orchestrator.progress_context().emit(
            axis_id=axis_id,
            step_name="compilation",
            phase=CompileProgressPhase,
            status=RunningProgressStatus,
            completed=completed,
            total=total,
            percent=(completed / total) * 100.0,
        )

    def _compile_axis_values(
        self,
        request: AxisCompilationRequest,
        axis_values: Sequence[str],
    ) -> Dict[str, CompiledContext]:
        request.pipeline.invocation_contract_provider
        compiled_contexts: Dict[str, CompiledContext] = {}
        responsible_axis_value = sorted(axis_values)[0]
        total_axis_values = len(axis_values)
        for completed, axis_id in enumerate(axis_values, start=1):
            compiled_contexts.update(
                self._compile_axis_value(
                    request=request,
                    axis_id=axis_id,
                    metadata_writer=axis_id == responsible_axis_value,
                )
            )
            self._emit_axis_compile_progress(
                axis_id,
                completed,
                total_axis_values,
            )
        return compiled_contexts

    @staticmethod
    def _open_axis_compiler(
        request: AxisCompilationRequest,
        axis_id: str,
        metadata_writer: bool,
        *,
        sequential_combinations: Sequence[tuple[object, ...]] | None = None,
        current_combination: tuple[object, ...] | None = None,
    ) -> tuple[CompilingContext, CompilationSession, PipelineCompiler]:
        context = request.context_for(axis_id)
        if sequential_combinations is not None:
            context.pipeline_sequential_mode = True
            context.pipeline_sequential_combinations = sequential_combinations
            context.current_sequential_combination = current_combination
        session = request.initialize_axis_session(context, metadata_writer)
        return context, session, PipelineCompiler(session)

    @staticmethod
    def _compile_initialized_context(
        request: AxisCompilationRequest,
        compiler: PipelineCompiler,
    ) -> CompiledContext:
        return compiler.compile_single_axis_context(
            materialization_planner=request.materialization_planner,
            enable_visualizer_override=request.enable_visualizer_override,
        )

    def _compile_axis_value(
        self,
        *,
        request: AxisCompilationRequest,
        axis_id: str,
        metadata_writer: bool,
    ) -> Dict[str, CompiledContext]:
        context, session, compiler = self._open_axis_compiler(
            request, axis_id, metadata_writer
        )
        compiler.validate_sequential_components_for_session()
        PipelineCompiler.analyze_pipeline_sequential_mode(
            context,
            session.global_config,
            self.orchestrator,
        )
        if (
            context.pipeline_sequential_mode
            and context.pipeline_sequential_combinations
        ):
            return self._compile_sequential_axis_contexts(
                request=request,
                temp_context=context,
                axis_id=axis_id,
                metadata_writer=metadata_writer,
            )
        return {axis_id: self._compile_initialized_context(request, compiler)}

    def _compile_sequential_axis_contexts(
        self,
        *,
        request: AxisCompilationRequest,
        temp_context: CompilingContext,
        axis_id: str,
        metadata_writer: bool,
    ) -> Dict[str, CompiledContext]:
        compiled_contexts: Dict[str, CompiledContext] = {}
        combinations = temp_context.pipeline_sequential_combinations or ()
        for combo_idx, combo in enumerate(combinations):
            _, _, compiler = self._open_axis_compiler(
                request,
                axis_id,
                metadata_writer,
                sequential_combinations=combinations,
                current_combination=combo,
            )
            compiled_contexts[f"{axis_id}__combo_{combo_idx}"] = (
                self._compile_initialized_context(request, compiler)
            )
        return compiled_contexts

    def _finalize_compilation(
        self,
        pipeline_definition: List[AbstractStep],
        compiled_contexts: Mapping[str, CompiledContext],
        effective_config: GlobalPipelineConfig,
    ) -> None:
        self._log_path_planning_summary(compiled_contexts)
        logger.info("Stripping attributes from pipeline definition steps.")
        strip_step_attributes(pipeline_definition, {})
        self.orchestrator._state = OrchestratorCompiled
        logger.info(
            f"Execution config: {effective_config.num_workers} workers configured for pipeline execution"
        )
        logger.info(
            f"Compilation complete: {len(compiled_contexts)} partition values compiled successfully"
        )
        logger.debug(
            "Pipeline definition stripped before compiler return: %s steps",
            len(pipeline_definition),
        )

    @staticmethod
    def _log_path_planning_summary(
        compiled_contexts: Mapping[str, CompiledContext],
    ) -> None:
        if not compiled_contexts:
            return
        first_context = next(iter(compiled_contexts.values()))
        logger.info("📁 PATH PLANNING SUMMARY:")
        logger.info("   Main pipeline output: %s", first_context.output_dataset_root)
        for step_id, plan in first_context.step_plans.items():
            plan.log_materialization_summary(step_id, logger)

    @staticmethod
    def _calculate_worker_assignments(
        axis_ids: list[str],
        num_workers: int,
    ) -> dict[str, list[str]]:
        """Assign compiled context keys to stable worker slots."""
        if num_workers <= 0:
            raise ValueError(f"num_workers must be >= 1, got {num_workers}")
        if len(set(axis_ids)) != len(axis_ids):
            raise ValueError(f"Duplicate axis IDs: {axis_ids}")

        slots: dict[str, list[str]] = {f"worker_{idx}": [] for idx in range(num_workers)}
        for idx, axis_id in enumerate(sorted(axis_ids)):
            slot = f"worker_{idx % num_workers}"
            slots[slot].append(axis_id)
        return {slot: owned for slot, owned in slots.items() if owned}

    @staticmethod
    def _write_compilation_debug_bundle_if_configured(
        pipeline_config: GlobalPipelineConfig,
        execution_bundle: CompiledExecutionBundle,
    ) -> None:
        compilation_debug_config = pipeline_config.require_section(
            CompilationDebugConfig
        )
        if not compilation_debug_config.enabled:
            return
        dump_path = compilation_debug_config.compiled_execution_bundle_path
        if dump_path is None:
            logger.warning(
                "CompilationDebugConfig enabled but no "
                "compiled_execution_bundle_path was set."
            )
            return
        dump_path = Path(dump_path)
        dump_path.parent.mkdir(parents=True, exist_ok=True)
        transport_bundle = execution_bundle.for_transport_serialization()
        with dump_path.open("wb") as handle:
            pickle.dump(
                transport_bundle.transport_contexts,
                handle,
                protocol=pickle.HIGHEST_PROTOCOL,
            )

    def compile_pipelines(
        self,
        pipeline_definition: List[AbstractStep],
        axis_filter: Optional[List[str]] = None,
        enable_visualizer_override: bool = False,
        is_zmq_execution: bool = False,
        debug_execution_policy: DebugExecutionPolicy = NoOpDebugExecutionPolicy(),
        *,
        resolved_config: GlobalPipelineConfig | None = None,
    ) -> CompiledExecutionBundle:
        """Compile-all phase: prepare execution artifacts for each axis value."""
        self._validate_compile_request(pipeline_definition)
        try:
            effective_config = (
                self.orchestrator.get_effective_config()
                if resolved_config is None
                else resolved_config
            )
            configured_values = self._configured_partition_values(effective_config)
            if configured_values is None:
                resolved_axis_filter: Optional[List[Union[str, int]]] = (
                    list(axis_filter) if axis_filter is not None else None
                )
            elif axis_filter:
                resolved_axis_filter = [
                    value for value in configured_values if value in axis_filter
                ]
                logger.info(
                    f"Intersected with axis_filter: {len(resolved_axis_filter)} partition values remain"
                )
            else:
                resolved_axis_filter = configured_values
            axis_values_to_process = self.orchestrator.get_component_keys(
                AxisFamily.active().partition_axis(),
                resolved_axis_filter,
                resolved_config=effective_config,
            )
            if not axis_values_to_process:
                logger.warning("No axis values found to process based on filter.")
                return _empty_compiled_bundle(
                    pipeline_definition, effective_config, is_zmq_execution,
                )

            logger.info(
                f"Starting compilation for axis values: {', '.join(axis_values_to_process)}"
            )

            pipeline_inputs = self._resolve_pipeline_once(pipeline_definition)
            if not pipeline_definition:
                logger.warning(
                    "All steps were disabled. Pipeline is empty after filtering."
                )
                return _empty_compiled_bundle(
                    pipeline_definition, effective_config, is_zmq_execution,
                )
            inputs = self.orchestrator.require_initialized_inputs()
            path_resolver = CompilationPathResolver(
                dataset_scope=CompilationDatasetScope.from_path(inputs.dataset_root),
                filemanager=self.orchestrator.filemanager,
                backend=Backend.DISK.value,
            )
            effective_config = resolve_declared_dataclass_paths(
                effective_config,
                path_resolver,
                owner="PipelineConfig",
            )
            num_workers = effective_config.num_workers
            num_workers = debug_execution_policy.compile_worker_count(num_workers)
            resolved_steps = tuple(
                resolve_declared_dataclass_paths(
                    step,
                    path_resolver,
                    owner=f"pipeline step {index}",
                )
                for index, step in enumerate(pipeline_inputs.steps)
            )
            pipeline_inputs = replace(
                pipeline_inputs,
                steps=resolved_steps,
            )
            self.validate_backend_compatibility(effective_config.vfs_config, inputs)
            global_step_axis_filters = self._resolve_global_step_axis_filters(
                pipeline_inputs,
                effective_config,
            )
            compile_validators = PipelineCompileValidator.bind_all(effective_config)
            axis_request = AxisCompilationRequest(
                orchestrator=self.orchestrator,
                global_config=effective_config,
                pipeline=pipeline_inputs,
                path_resolver=path_resolver,
                global_step_axis_filters=global_step_axis_filters,
                materialization_planner=MaterializationFlagPlanner(
                    pipeline_config=effective_config,
                    source_handler=inputs.source_handler,
                    filemanager=self.orchestrator.filemanager,
                    input_dir=inputs.input_dir,
                    available_axis_values=self.orchestrator.get_component_keys(
                        AxisFamily.active().partition_axis(),
                        resolved_config=effective_config,
                    ),
                ),
                source_projections_by_axis=DEFAULT_SOURCE_PROJECTION_CACHE.partition_by_axes(
                    self.orchestrator.source_workspace_projection(
                        resolved_config=effective_config
                    ),
                    axis_ids=axis_values_to_process,
                ),
                enable_visualizer_override=enable_visualizer_override,
                is_zmq_execution=is_zmq_execution,
                compile_validators=compile_validators,
            )
            pipeline_inputs.validate_source_group_domains(
                self.orchestrator, effective_config
            )
            PipelineCompileValidator.validate_all_pipelines(
                compile_validators,
                axis_request,
            )
            compiled_contexts = self._compile_axis_values(
                axis_request,
                axis_values_to_process,
            )
            worker_assignments = self._calculate_worker_assignments(
                list(compiled_contexts.keys()),
                num_workers,
            )
            runtime_environment = debug_execution_policy.compiled_runtime_environment(
                CompiledRuntimeEnvironmentPlan.from_global_config(
                    effective_config,
                    compiled_contexts=compiled_contexts,
                    server_mode=is_zmq_execution,
                )
            )
            self._finalize_compilation(
                pipeline_definition,
                compiled_contexts,
                effective_config,
            )
            execution_bundle = CompiledExecutionBundle.from_runtime_contexts(
                pipeline_definition=pipeline_definition,
                runtime_contexts=compiled_contexts,
                worker_assignments=worker_assignments,
                runtime_environment=runtime_environment,
            )
            self._write_compilation_debug_bundle_if_configured(
                effective_config,
                execution_bundle,
            )
            return execution_bundle
        except Exception as e:
            self.orchestrator._state = OrchestratorCompileFailed
            logger.error(f"Failed to compile pipelines: {e}")
            raise
