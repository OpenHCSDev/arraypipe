"""Orchestrator-level multi-axis pipeline compilation coordination."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import logging
from pathlib import Path
from typing import List, Optional, Union

from objectstate import ScopeKey

from arraypipe.axes.axis_declarations import AxisFamily, GroupingDeclaration
from arraypipe.axes.axis_filter import (
    StepAxisFilterMap,
    StepAxisFilterResolution,
    StepAxisFilterSet,
)
from arraypipe.array_callable.function_step_transport import reference_pipeline_in_place
from arraypipe.config.pipeline_config import GlobalPipelineConfig
from arraypipe.config.streaming_config_base import PartitionFilterConfig
from arraypipe.context.processing_context import CompilingContext
from arraypipe.dataset_sources.source import DatasetSource
from arraypipe.array_pipeline.compiled_execution import (
    CompiledExecutionBundle,
    CompiledRuntimeEnvironmentPlan,
)
from arraypipe.execution.orchestrator_states import OrchestratorState
from arraypipe.util.vfs_protocol import FileManagerLike
from arraypipe.array_pipeline.compilation_session import (
    CompilationPathResolver,
    CompilationSession,
)
from arraypipe.pipeline.compile_validators import PipelineCompileValidator
from arraypipe.array_pipeline.compiler import PipelineCompiler
from arraypipe.pipeline.materialization_flag_planner import (
    DatasetInputSourceFields,
    MaterializationFlagPlanner,
)
from arraypipe.array_pipeline.resolved_pipeline_definition import ResolvedPipelineDefinition
from arraypipe.progress.types import ProgressExecutionContext
from arraypipe.dataset_sources.source_matching import SourceImageSetIdentityPolicy
from arraypipe.source.source_workspace_projection import (
    VirtualWorkspaceSourceProjection,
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

    @abstractmethod
    def require_pipeline_config(self) -> GlobalPipelineConfig: ...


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


