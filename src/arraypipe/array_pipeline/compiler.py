"""Compile saved pipeline declarations without creating editor lifecycles.

ObjectState owns saved inheritance and provenance resolution. The resolved
pipeline retains those admission facts; live UI states remain in their registry.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
import itertools
import logging
from pathlib import Path
from typing import Callable, List, Optional, Sequence

from arraybridge import MemoryType
from arraypipe.util.process_environment import ProcessEnvironment
from objectstate import get_base_type_for_lazy
from polystore.constants import Backend
from polystore.metadata_writer import get_subdirectory_name

from arraypipe.axes.axis_declarations import Axis
from arraypipe.array_callable.function_pattern_syntax import (
    ABSOLUTE_ONLY_PATH_RESOLVER,
    DeclaredPathResolver,
)
from arraypipe.config.pipeline_config import GlobalPipelineConfig
from arraypipe.config.streaming_config_base import StreamingConfig
from arraypipe.context.processing_context import (
    CompiledContext,
    CompilingContext,
    RequiredVisualizer,
)
from arraypipe.source.workspace_metadata import WorkspaceMetadataHandler
from arraypipe.array_pipeline.compiled_step_plan import CompiledStepPlan
from arraypipe.array_pipeline.step_plan_components import (
    FrameworkDeviceAssignment,
    InputConversionPlan,
    RuntimeArtifactMaterializationPlan,
    SequentialRuntimeFilter,
    SequentialRuntimeFilterPlan,
)
from arraypipe.array_pipeline.compilation_session import CompilationSession
from arraypipe.pipeline.compile_validators import PipelineCompileValidator
from arraypipe.array_pipeline.funcstep_contract_validator import validate_pipeline
from arraypipe.pipeline.materialization_flag_planner import MaterializationFlagPlanner
from arraypipe.array_pipeline.path_planner import prepare_pipeline_paths
from arraypipe.array_pipeline.path_planner_execution_groups import PathPlannerExecutionGroups
from arraypipe.array_pipeline.resolved_pipeline_definition import ResolvedPipelineDefinition
from arraypipe.source.source_workspace_projection import VirtualWorkspaceSourceProjection
from arraypipe.steps.abstract import AbstractStep
from arraypipe.callable.callable_request_binding import PayloadAxisRequirement
from arraypipe.array_callable.compiled_function_group import CompiledFunctionGroup
from arraypipe.payload.image_file_serialization import require_image_file_source_metadata
from arraypipe.dataset_sources.source_binding_plans import CompiledSourceBindingPlan
from arraypipe.dataset_sources.source_binding_roles import PrimaryPlaneRole


@dataclass(frozen=True, slots=True)
class PayloadAxisRequirementValidator:
    """Prove callable-declared payload-axis requirements for one compilation session."""

    session: CompilationSession

    def validate(self) -> None:
        """Prove every callable-declared payload-axis requirement before execution."""
        failures: list[str] = []
        for step_index, plan in self.session.plans.items():
            pattern = plan.compiled_function_pattern
            if pattern is None:
                continue
            for group in pattern.groups:
                for invocation_index, invocation in enumerate(group.invocations):
                    requirement = invocation.contract.payload_axis_requirement
                    if requirement is None:
                        continue
                    owner = (
                        f"step {step_index} ({plan.step_name!r}), group "
                        f"{group.group_key!r}, invocation "
                        f"{invocation.contract.function_name!r}"
                    )
                    prefix_proof = group.payload_axis_proof(
                        requirement,
                        stop_before=invocation_index,
                    )
                    prefix_proof.validate_obligation(
                        failure_message=lambda unproved: (
                            f"{owner}: requirement {requirement.label} "
                            "is not preserved by earlier callable "
                            f"{unproved.contract.function_name!r} in the "
                            "same group."
                        ),
                        source_validation=lambda: self._validate_inherited_requirement(
                            plan=plan,
                            group=group,
                            grouped_pattern=pattern.is_grouped,
                            owner=owner,
                            requirement=requirement,
                            failures=failures,
                        ),
                        failures=failures,
                    )
        if failures:
            raise ValueError(
                "Payload axis requirements failed before execution:\n- "
                + "\n- ".join(failures)
            )

    def _validate_source_anchor(
        self,
        plan: CompiledStepPlan,
        group: CompiledFunctionGroup,
        *,
        owner: str,
        grouped_pattern: bool,
        requirement: PayloadAxisRequirement,
        failures: list[str],
    ) -> bool:
        """Validate an exact source anchor, or leave ancestry work outstanding."""
        declared_plan = plan.source_binding_plan
        if grouped_pattern and not plan.execution_group_scope.as_grouped():
            raise ValueError(
                f"{owner}: cannot project source bindings for a grouped callable "
                "pattern without a routed component scope."
            )
        execution_scope = plan.execution_group_scope
        source_binding_plan = CompiledSourceBindingPlan()
        component_value = None
        try:
            if not declared_plan.has_primary_content:
                component_value = None
            elif not grouped_pattern:
                component_value = execution_scope.single_key()
            else:
                component_value = execution_scope.resolve_runtime_key(group.group_key)
            if declared_plan.has_primary_content:
                main_flow_refs = group.main_flow_input_refs_for_component(
                    execution_scope,
                    component_value,
                    source_bindings=declared_plan,
                )
                source_binding_plan = (
                    declared_plan.for_artifact_refs(main_flow_refs)
                    if main_flow_refs is not None
                    else declared_plan.for_main_flow_scope(
                        component=execution_scope.component,
                        group_key=component_value,
                    )
                )
        except ValueError as error:
            routed_group = group.group_key if grouped_pattern else component_value
            raise ValueError(
                f"{owner}: cannot project source bindings for routed group "
                f"{routed_group!r} on "
                f"{execution_scope.component_label!r}: {error}"
            ) from error
        if source_binding_plan.primary_plane_bindings:
            self._validate_pipeline_start_requirement(
                source_binding_plan=source_binding_plan,
                owner=owner,
                requirement=requirement,
                failures=failures,
            )
            return True
        if plan.requires_terminal_source_projection:
            raise ValueError(
                f"{owner}: no exact primary source-binding projection represents "
                f"this callable's main flow at step {plan.step_index}."
            )
        return False

    def _validate_inherited_requirement(
        self,
        *,
        plan: CompiledStepPlan,
        group: CompiledFunctionGroup,
        grouped_pattern: bool,
        owner: str,
        requirement: PayloadAxisRequirement,
        failures: list[str],
    ) -> bool:
        """Validate inheritance until a declaration creates the required payload axis."""
        if self._validate_source_anchor(
            plan,
            group,
            owner=owner,
            grouped_pattern=grouped_pattern,
            requirement=requirement,
            failures=failures,
        ):
            return True
        try:
            ancestry = self.session.main_flow_plan_ancestry(plan.step_index)
        except ValueError as error:
            failures.append(
                f"{owner}: requirement {requirement.label} has an "
                f"invalid compiled step dependency: {error}"
            )
            return True

        for producer in ancestry[1:]:
            producer_pattern = producer.compiled_function_pattern
            if not producer.has_compiled_function_pattern or producer_pattern is None:
                failures.append(
                    f"{owner}: requirement {requirement.label} has no "
                    f"compiled producer proof for step {producer.step_index}."
                )
                return True
            try:
                producer_group = producer_pattern.group_for_component(group.group_key)
            except ValueError as error:
                failures.append(
                    f"{owner}: requirement {requirement.label} cannot "
                    f"select a producing group from step "
                    f"{producer.step_index}: {error}"
                )
                return True
            if producer_group is None:
                failures.append(
                    f"{owner}: requirement {requirement.label} has no "
                    f"producer group {group.group_key!r} at step {producer.step_index}."
                )
                return True
            if not producer_group.invocations:
                failures.append(
                    f"{owner}: requirement {requirement.label} has an "
                    f"empty producer group at step {producer.step_index}."
                )
                return True
            proof = producer_group.payload_axis_proof(requirement)
            if proof.validate_obligation(
                failure_message=lambda unproved: (
                    f"{owner}: requirement {requirement.label} is not "
                    f"preserved by producer step {producer.step_index} callable "
                    f"{unproved.contract.function_name!r}."
                ),
                source_validation=lambda: self._validate_source_anchor(
                    producer,
                    producer_group,
                    owner=owner,
                    grouped_pattern=producer_pattern.is_grouped,
                    requirement=requirement,
                    failures=failures,
                ),
                failures=failures,
            ):
                return True

        current = ancestry[-1]
        try:
            current.main_input_dependency.require_pipeline_start()
        except ValueError as error:
            failures.append(
                f"{owner}: requirement {requirement.label} cannot be "
                f"traced to an exact pipeline-start source: {error}"
            )
            return True
        self._validate_pipeline_start_requirement(
            source_binding_plan=CompiledSourceBindingPlan(),
            owner=owner,
            requirement=requirement,
            failures=failures,
        )
        return True

    def _validate_pipeline_start_requirement(
        self,
        *,
        source_binding_plan: CompiledSourceBindingPlan,
        owner: str,
        requirement: PayloadAxisRequirement,
        failures: list[str],
    ) -> None:
        """Validate every exact selected source for one pipeline-start callable."""
        workspace_projection = self.session.source_workspace_projection
        declared_bindings = source_binding_plan.primary_plane_bindings
        if declared_bindings:
            selected = tuple(
                (source_projection, binding.load_as_monochrome, binding.alias)
                for binding in declared_bindings
                for source_projection in (
                    projection
                    for projection in (
                        workspace_projection.source_projections_by_virtual_path.values()
                    )
                    if projection.matches_binding(binding)
                )
            )
            matched_aliases = frozenset(alias for _, _, alias in selected)
            for binding in declared_bindings:
                if binding.alias not in matched_aliases:
                    failures.append(
                        f"{owner}: no exact source projection proves binding "
                        f"{binding.alias!r} for requirement "
                        f"{requirement.label}."
                    )
        else:
            selected = tuple(
                (projection, False, "<pipeline-start>")
                for projection in (
                    workspace_projection.source_projections_by_virtual_path.values()
                )
                if projection.projection_role is PrimaryPlaneRole
            )
        if not selected:
            failures.append(
                f"{owner}: no exact selected source proves requirement "
                f"{requirement.label}."
            )
            return

        filemanager = self.session.context.filemanager
        workspace_root = workspace_projection.workspace_root
        if filemanager is None or workspace_root is None:
            failures.append(
                f"{owner}: exact physical source headers cannot be resolved "
                "without a file manager and virtual-workspace root."
            )
            return

        for source_projection, load_as_monochrome, binding_alias in selected:
            source_ref = source_projection.ref
            try:
                physical_source = filemanager.physical_source_path(
                    source_ref.backend_address,
                    source_ref.backend,
                    base_path=workspace_root,
                )
                if physical_source is None:
                    raise ValueError(
                        "storage backend does not expose a physical source path"
                    )
                source_path = Path(physical_source)
                metadata = require_image_file_source_metadata(source_path)
                requirement.validate_source_metadata(
                    metadata,
                    source_path=source_path,
                    load_as_monochrome=load_as_monochrome,
                )
            except (OSError, ValueError) as error:
                failures.append(
                    f"{owner}: binding {binding_alias!r}, source "
                    f"{source_ref.backend_address!r} does not prove "
                    f"{requirement.label}: {error}"
                )



DEFAULT_BACKEND = Backend.MEMORY


REQUIRES_DISK_READ = "requires_disk_read"


REQUIRES_DISK_WRITE = "requires_disk_write"


FORCE_DISK_WRITE = "force_disk_write"


READ_BACKEND = "read_backend"


WRITE_BACKEND = "write_backend"


def resolve_framework_devices(
    memory_types: frozenset[MemoryType],
    *,
    preferred_device_id: int = 0,
) -> FrameworkDeviceAssignment:
    """Resolve one pipeline's declaration-derived GPU footprint."""

    if not memory_types:
        return FrameworkDeviceAssignment()
    if ProcessEnvironment.gpu_imports_disabled():
        raise ValueError(
            "GPU execution was requested while GPU imports are disabled for "
            "this process."
        )

    assignments: dict[MemoryType, int] = {}
    missing_packages: list[str] = []
    unavailable_devices: list[str] = []
    for memory_type in sorted(memory_types, key=lambda item: item.value):
        framework = memory_type.library.import_if_installed()
        if framework is None:
            missing_packages.append(memory_type.library.import_name)
            continue
        available = tuple(
            device.index for device in memory_type.library.accelerator_devices()
        )
        if not available:
            unavailable_devices.append(memory_type.library.display_name)
            continue
        assignments[memory_type] = (
            preferred_device_id
            if preferred_device_id in available
            else available[0]
        )

    if missing_packages:
        raise ValueError(
            "Required GPU framework packages are not installed: "
            f"{', '.join(missing_packages)}."
        )
    if unavailable_devices:
        raise ValueError(
            "No GPU device is available through: "
            f"{', '.join(unavailable_devices)}."
        )
    return FrameworkDeviceAssignment.from_mapping(assignments)


def assign_framework_devices(
    step_plans: dict[int, CompiledStepPlan],
) -> None:
    """Assign the pipeline footprint and project exact bindings to each step."""

    required_memory_types = frozenset(
        memory_type
        for step_plan in step_plans.values()
        for memory_type in step_plan.gpu_memory_types
    )
    pipeline_assignment = resolve_framework_devices(required_memory_types)
    for step_plan in step_plans.values():
        step_plan.device_assignment = pipeline_assignment.select(
            step_plan.gpu_memory_types
        )
        pattern = step_plan.compiled_function_pattern
        if pattern is not None:
            step_plan.compiled_function_pattern = replace(
                pattern,
                groups=tuple(
                    replace(
                        group,
                        invocations=tuple(
                            invocation.with_device_assignment(
                                step_plan.device_assignment
                            )
                            for invocation in group.invocations
                        ),
                    )
                    for group in pattern.groups
                ),
            )


logger = logging.getLogger(__name__)


MATERIALIZATION_PLAN_REQUIREMENTS = (
    (READ_BACKEND, lambda plan: plan.read_backend),
    (WRITE_BACKEND, lambda plan: plan.write_backend),
)

FUNCTION_MEMORY_PLAN_REQUIREMENTS = (
    ("input_memory_type", lambda plan: plan.input_memory_type),
    ("output_memory_type", lambda plan: plan.output_memory_type),
    ("compiled_function_pattern", lambda plan: plan.compiled_function_pattern),
)


@dataclass(frozen=True, slots=True)
class PipelineCompiler:
    """
    Compiles a pipeline by populating step plans within a ProcessingContext.

    This class provides static methods that are called sequentially by the
    PipelineOrchestrator for each partition axis value's ProcessingContext. Each method
    is responsible for a specific part of the compilation process, such as
    path planning, artifact I/O resolution, materialization flag setting,
    memory contract validation, and device resource assignment.
    """

    session: CompilationSession

    @staticmethod
    def initialize_step_plans_for_context(
        context: CompilingContext,
        pipeline: ResolvedPipelineDefinition,
        orchestrator,
        global_config: GlobalPipelineConfig,
        source_workspace_projection: VirtualWorkspaceSourceProjection,
        metadata_writer: bool = False,
        dataset_root: Optional[Path] = None,
        path_resolver: DeclaredPathResolver = ABSOLUTE_ONLY_PATH_RESOLVER,
        is_zmq_execution: bool = False,
        compile_validators: tuple[PipelineCompileValidator, ...] = (),
        # base_input_dir and axis_id parameters removed, will use from context
    ) -> CompilationSession:
        """
        Initializes step_plans by calling PipelinePathPlanner.prepare_pipeline_paths,
        which handles primary paths, artifact I/O path planning and linking, and chainbreaker status.
        Then, this method supplements the plans with non-I/O FunctionStep-specific attributes.

        Args:
            context: ProcessingContext to initialize step plans for
            pipeline: Ordered resolved steps with saved provenance and scope identities
            orchestrator: Orchestrator instance for axis filter resolution
            metadata_writer: If True, this partition is responsible for creating workspace metadata files
            dataset_root: Path to dataset root for materialization conversion detection
            global_config: Resolved global compiler configuration

        Returns:
            The axis-scoped compilation session used by all downstream stages.
        """
        logger.debug("Using pipeline-resolved steps for context %s", context.axis_id)
        session = CompilationSession.from_context(
            context=context,
            pipeline=pipeline,
            orchestrator=orchestrator,
            global_config=global_config,
            source_workspace_projection=source_workspace_projection,
            metadata_writer=metadata_writer,
            dataset_root=dataset_root,
            path_resolver=path_resolver,
            is_zmq_execution=is_zmq_execution,
            compile_validators=compile_validators,
        )

        compiler = PipelineCompiler(session)
        compiler._ensure_initial_step_plans()
        compiler._configure_input_conversion_if_needed()
        compiler._plan_context_paths()
        compiler._supplement_step_plans()
        compiler._collect_streaming_configs()
        return session

    @staticmethod
    def _missing_plan_fields(
        plan: CompiledStepPlan,
        requirements: Sequence[tuple[str, Callable[[CompiledStepPlan], object | None]]],
    ) -> list[str]:
        return [name for name, read_field in requirements if read_field(plan) is None]

    def _ensure_initial_step_plans(
        self,
    ) -> None:
        session = self.session
        for step_index, step in enumerate(session.pipeline.steps):
            if step_index not in session.plans:
                session.plans[step_index] = CompiledStepPlan.for_step(
                    step_index=step_index,
                    step_name=step.name,
                    axis_id=session.axis_id,
                )

    def _configure_input_conversion_if_needed(
        self,
    ) -> None:
        session = self.session
        session.global_config.vfs_config.materialization_backend.configure_input_conversion(
            self
        )

    def _configure_input_conversion_for_backend(
        self,
        backend: Backend,
    ) -> None:
        session = self.session
        context = session.context
        steps = session.pipeline.steps
        dataset_root = session.dataset_root
        if not steps or dataset_root is None:
            return
        available_backends = context.source_handler.available_backends(
            dataset_root
        )
        if backend in available_backends:
            return

        workspace_metadata_handler = WorkspaceMetadataHandler(context.filemanager)
        metadata = workspace_metadata_handler.at(dataset_root)._load_metadata_dict()
        subdirs = metadata["subdirectories"]
        original_subdir = get_subdirectory_name(context.input_dir, dataset_root)
        uses_virtual_workspace = (
            Backend.VIRTUAL_WORKSPACE.value
            in subdirs[original_subdir]["available_backends"]
        )

        target_subdir = backend.value if uses_virtual_workspace else original_subdir
        context.step_plans[0].input_conversion = InputConversionPlan(
            output_dir=dataset_root / target_subdir,
            backend=backend.value,
            uses_virtual_workspace=uses_virtual_workspace,
            original_subdir=original_subdir,
        )
        logger.debug(
            "Input conversion to %s enabled for first step: %s",
            backend.value,
            steps[0].name,
        )

    def _plan_context_paths(
        self,
    ) -> None:
        session = self.session
        prepare_pipeline_paths(session)

    def _supplement_step_plans(self) -> None:
        session = self.session
        for step_index, step in enumerate(session.pipeline.steps):
            if step_index not in session.plans:
                logger.error(
                    "Critical error: Step %s (index: %s) not found in step_plans after path planning phase.",
                    step.name,
                    step_index,
                )
                session.plans[step_index] = CompiledStepPlan.for_step(
                    step_index=step_index,
                    step_name=step.name,
                    axis_id=session.axis_id,
                    error="Missing from path planning phase by PipelinePathPlanner",
                    create_workspace_metadata=session.metadata_writer,
                )
                continue

            current_plan = session.plans[step_index]
            current_plan.step_scope_id = session.pipeline.step_scope_ids[step_index]
            current_plan.step_name = step.name
            current_plan.axis_id = session.axis_id
            current_plan.create_workspace_metadata = session.metadata_writer
            current_plan.variable_components = (
                step.processing_config.variable_components
            )
            current_plan.group_by = PathPlannerExecutionGroups.normalized_group_by(
                step,
            )
            declared_group_by = step.processing_config.group_by
            if current_plan.group_by is not declared_group_by:
                logger.warning(
                    "Step %r uses a non-routed function pattern with group_by=%s "
                    "also present in variable_components; compiled group_by is "
                    "Ungrouped because variable_components owns the runtime "
                    "stack axis.",
                    step.name,
                    declared_group_by.name,
                )
            current_plan.input_source = step.processing_config.input_source
            current_plan.sequential_processing = step.processing_config
            current_plan.sequential_filter_plan = (
                self._compile_sequential_runtime_filter_plan()
            )

    def _compile_sequential_runtime_filter_plan(
        self,
    ) -> SequentialRuntimeFilterPlan:
        session = self.session
        current_combination = session.context.current_sequential_combination
        if not current_combination:
            return SequentialRuntimeFilterPlan.disabled()

        sequential_components = PipelineCompiler._sequential_components(
            session.global_config
        )
        if not sequential_components:
            return SequentialRuntimeFilterPlan.disabled()

        filtered_components = tuple(
            seq_component
            for seq_component in sequential_components
            if len(
                session.orchestrator.get_component_keys(
                    seq_component,
                    resolved_config=session.global_config,
                )
            )
            > 1
        )
        if len(filtered_components) != len(current_combination):
            raise ValueError(
                "Sequential runtime filter cardinality mismatch: "
                f"{len(filtered_components)} components for "
                f"{len(current_combination)} active values."
            )
        return SequentialRuntimeFilterPlan(
            tuple(
                SequentialRuntimeFilter(seq_component, str(value))
                for seq_component, value in zip(
                    filtered_components,
                    current_combination,
                    strict=True,
                )
            )
        )

    def _collect_streaming_configs(
        self,
    ) -> None:
        session = self.session
        streaming_config_types = tuple(StreamingConfig.__registry__.values())
        for step_index, step in enumerate(session.pipeline.steps):
            step_plan = session.plans[step_index]
            for config_type in streaming_config_types:
                self._collect_streaming_config(step_index,
                    step,
                    step_plan,
                    config_type,
                )

    def _collect_streaming_config(
        self,
        step_index: int,
        step: AbstractStep,
        step_plan: CompiledStepPlan,
        config_type: type[StreamingConfig],
    ) -> None:
        session = self.session
        resolved_config_type = get_base_type_for_lazy(config_type) or config_type
        configs = tuple(
            value
            for value in vars(step).values()
            if isinstance(value, resolved_config_type)
        )
        if not configs:
            return
        defaults_enabled = step.streaming_defaults.enabled
        for config_obj in configs:
            per_stream_enabled = config_obj.enabled
            enabled = True if defaults_enabled is True else per_stream_enabled
            compiled_pattern = step_plan.compiled_function_pattern
            runtime_required = bool(
                compiled_pattern is not None
                and any(
                    binding.value is config_obj
                    for invocation in compiled_pattern.iter_invocations()
                    for binding in invocation.runtime_parameter_bindings
                )
            )
            config_key = config_obj.viewer_family.config_key
            if session.is_zmq_execution:
                logger.info(
                    "Streaming resolution: step=%s field=%s defaults_enabled=%r per_stream_enabled=%r effective_enabled=%r",
                    step_index,
                    config_key,
                    defaults_enabled,
                    per_stream_enabled,
                    enabled,
                )
            if enabled is not True and not runtime_required:
                continue

            backend_name = config_obj.viewer_family.backend.name
            required_visualizer = RequiredVisualizer(
                backend_name=backend_name,
                config=replace(config_obj, enabled=enabled is True),
            )
            if required_visualizer not in session.context.required_visualizers:
                session.context.required_visualizers.append(required_visualizer)
                logger.info(
                    "Streaming enabled for step %s, field %s (backend=%s)",
                    step_index,
                    config_key,
                    backend_name,
                )

            if enabled is True:
                step_plan.streaming_configs[config_key] = config_obj

    # _prepare_materialization_flags is removed as MaterializationFlagPlanner.prepare_pipeline_flags
    # now modifies context.step_plans in-place and takes context directly.

    def declare_zarr_stores(self) -> None:
        """
        Declare zarr store creation functions for runtime execution.

        This method runs after path planning but before materialization flag planning
        to declare which steps need zarr stores and provide the metadata needed
        for runtime store creation.

        Args:
            session: Axis-scoped compiler session.
        """
        session = self.session

        for step_index in range(session.step_count):
            session.plan(step_index).zarr_config = None
        if not session.step_count:
            return
        session.global_config.vfs_config.materialization_backend.declare_materialization_stores(
            session
        )

    def plan_materialization_flags(
        self,
        materialization_planner: MaterializationFlagPlanner,
    ) -> None:
        """
        Plans and injects materialization flags into context.step_plans
        by calling MaterializationFlagPlanner.
        """
        session = self.session
        context = session.context
        if not context.step_plans:
            logger.warning(
                "step_plans is empty in context for materialization planning. This may be valid if pipeline is empty."
            )
            return

        materialization_planner.prepare_pipeline_flags(context, session.pipeline.steps)

        # Post-check (optional, but good for ensuring contracts are met by the planner)
        for step_index, step in enumerate(session.pipeline.steps):
            if step_index not in context.step_plans:
                # This should not happen if prepare_pipeline_flags guarantees plans for all steps
                logger.error(
                    f"Step {step.name} (index: {step_index}) missing from step_plans after materialization planning."
                )
                continue

            plan = context.step_plans[step_index]
            # Check for keys that FunctionStep actually uses during execution
            missing_keys = PipelineCompiler._missing_plan_fields(
                plan,
                MATERIALIZATION_PLAN_REQUIREMENTS,
            )
            if missing_keys:
                logger.error(
                    f"Materialization flag planning incomplete for step {step.name} (index: {step_index}). "
                    f"Missing required keys: {missing_keys}."
                )
        self._compile_runtime_artifact_materialization_plans(materialization_planner,
        )

    def _compile_runtime_artifact_materialization_plans(
        self,
        materialization_planner: MaterializationFlagPlanner,
    ) -> None:
        session = self.session
        globally_enabled = bool(session.global_config.materialize_runtime_artifacts)
        persistent_backend = None
        persistent_step_indexes: set[int] = set()
        for step_index, step_plan in session.plans.items():
            has_explicit_output = any(
                output.for_output_compile_runtime_artifact_materialization_plans()
                for output in step_plan.artifact_outputs.values()
            )
            if globally_enabled or has_explicit_output:
                persistent_step_indexes.add(step_index)

        if persistent_step_indexes:
            persistent_backend = (
                materialization_planner.resolve_backend(
                    session.global_config.vfs_config.materialization_backend.backend,
                )
            )
        for step_index, step_plan in session.plans.items():
            persistent_enabled = step_index in persistent_step_indexes
            step_plan.runtime_artifact_materialization = (
                RuntimeArtifactMaterializationPlan(
                    persistent_enabled=persistent_enabled,
                    persistent_backend=(
                        persistent_backend if persistent_enabled else None
                    ),
                )
            )

    @staticmethod
    def validate_sequential_components_compatibility(
        steps: Sequence[AbstractStep],
        sequential_components: List,
    ) -> None:
        """
        Validate that no step's variable_components overlap with pipeline's sequential_components.

        Args:
            steps: ObjectState-resolved pipeline steps
            sequential_components: Sequential axes from pipeline config

        Raises:
            ValueError: If any step has variable_components that overlap with sequential_components
        """
        if not sequential_components:
            return

        seq_comp_values = {sc.name for sc in sequential_components}

        for step in steps:
            step.validate_sequential_components_compatibility(seq_comp_values)

    @staticmethod
    def _sequential_components(
        global_config: GlobalPipelineConfig,
    ) -> tuple[type[Axis], ...]:
        seq_config = global_config.sequential_processing_config
        if not seq_config or not seq_config.sequential_components:
            return ()
        return tuple(seq_config.sequential_components)

    @staticmethod
    def analyze_pipeline_sequential_mode(
        context: CompilingContext,
        global_config: GlobalPipelineConfig,
        orchestrator: PipelineOrchestrator,
    ) -> None:
        """
        Configure pipeline-wide sequential processing mode from pipeline-level config.
        Precomputes sequential combinations at compile time.

        Args:
            context: ProcessingContext to configure
            global_config: GlobalPipelineConfig containing SequentialProcessingConfig
            orchestrator: PipelineOrchestrator with source handler for pattern discovery
        """

        # Get pipeline-level sequential processing config
        seq_comps = PipelineCompiler._sequential_components(global_config)

        if seq_comps:
            # Enable pipeline-wide sequential mode
            context.pipeline_sequential_mode = True

            # Precompute combinations from orchestrator's component keys cache
            # This cache is populated from source discovery during init, so it's always available

            # Extract component values from orchestrator's cache for each sequential component
            # Filter out components with only 1 value (no point in sequential processing)
            component_values_lists = []
            filtered_seq_comps = []

            for seq_comp in seq_comps:
                # Get component values from orchestrator's cache (populated from filename parsing)
                component_values = orchestrator.get_component_keys(
                    seq_comp, resolved_config=global_config
                )


                if not component_values:
                    logger.warning(f"No {seq_comp} values found in orchestrator cache")
                    component_values_lists.append([])
                elif len(component_values) == 1:
                    logger.info(
                        f"Sequential component '{seq_comp}' has only 1 value - ignoring for sequential processing"
                    )
                else:
                    # Only include components with multiple values
                    component_values_lists.append(component_values)
                    filtered_seq_comps.append(seq_comp)
                    logger.debug(
                        f"Sequential component '{seq_comp}': {len(component_values)} values from cache"
                    )

            # Generate all combinations using Cartesian product
            if component_values_lists and all(component_values_lists):
                combinations = list(itertools.product(*component_values_lists))
                context.pipeline_sequential_combinations = combinations
                logger.info(
                    f"Pipeline sequential mode: ENABLED (components: {tuple(filtered_seq_comps)}, "
                    f"combinations: {len(combinations)})"
                )
            else:
                # No components with multiple values - disable sequential mode
                context.pipeline_sequential_mode = False
                context.pipeline_sequential_combinations = None
                logger.info(
                    "Pipeline sequential mode: DISABLED (all sequential components have ≤1 value)"
                )
        else:
            # No sequential processing configured
            context.pipeline_sequential_mode = False
            context.pipeline_sequential_combinations = None
            logger.debug(
                "Pipeline sequential mode: DISABLED (no sequential components configured)"
            )

    def validate_memory_contracts(self) -> None:
        """
        Validates FunctionStep memory contracts, dict patterns, and adds memory type info to context.step_plans.

        Args:
            context: ProcessingContext to validate
            steps_definition: List of AbstractStep objects
            orchestrator: Optional orchestrator for dict pattern key validation
        """
        session = self.session
        context = session.context

        validate_pipeline(
            steps=session.pipeline.steps,
            pipeline_context=context,  # Pass context so validator can access step plans for memory type overrides
        )

        for step_index, step in enumerate(session.pipeline.steps):
            step.validate_memory_contract(
                step_index,
                context,
                PipelineCompiler._missing_plan_fields,
                FUNCTION_MEMORY_PLAN_REQUIREMENTS,
            )

    def assign_framework_device_resources(self) -> None:
        """Resolve each step's declaration-derived framework device footprint."""
        session = self.session
        context = session.context

        assign_framework_devices(context.step_plans)

        for step_index, step_plan_val in context.step_plans.items():
            if step_plan_val.requires_gpu:
                if not step_plan_val.device_assignment.bindings:
                    step_name = step_plan_val.step_name
                    raise AssertionError(
                        "Framework device resolution must assign bindings for step "
                        f"{step_name} (index: {step_index}) "
                        f"with GPU memory types."
                    )

    def apply_global_visualizer_override(
        self, global_enable_visualizer: bool
    ) -> None:
        """
        Applies global visualizer override to all step_plans in the context.
        """
        session = self.session
        context = session.context

        if global_enable_visualizer:
            if not context.step_plans:
                return  # Guard against empty step_plans
            for step_index, plan in context.step_plans.items():
                plan.visualize = True
                logger.info(
                    f"Global visualizer override: Step '{plan.step_name}' marked for visualization."
                )

    def resolve_lazy_dataclasses(self) -> None:
        """
        Resolve all lazy dataclass instances in step plans to their base configurations.

        All configs are already admitted by saved declaration resolution.
        This method now just ensures step plans reference the resolved configs.

        Args:
            session: Axis-scoped compiler session.
        """
        session = self.session
        # Configs are already resolved in the saved pipeline declaration.
        # No additional resolution needed - step plans already contain resolved configs
        logger.debug(
            f"Step plans already resolved via ObjectState for {len(session.pipeline.steps)} steps"
        )

    def compile_single_axis_context(
        self,
        *,
        materialization_planner: MaterializationFlagPlanner,
        enable_visualizer_override: bool,
    ) -> CompiledContext:
        """Finish a nonsequential axis using its validated initial plan."""
        session = self.session
        context = session.context
        self.declare_zarr_stores()
        self.plan_materialization_flags(materialization_planner)
        self._run_post_plan_compile_stages(
            enable_visualizer_override=enable_visualizer_override,
        )
        return context.freeze()

    def _run_post_plan_compile_stages(
        self,
        *,
        enable_visualizer_override: bool,
    ) -> None:
        session = self.session
        self.validate_memory_contracts()
        self.validate_source_workspace_projection()
        PayloadAxisRequirementValidator(session).validate()
        self.assign_framework_device_resources()
        PipelineCompileValidator.validate_all_sessions(
            session.compile_validators,
            session,
        )
        if enable_visualizer_override:
            self.apply_global_visualizer_override(True)
        self.resolve_lazy_dataclasses()

    def validate_source_workspace_projection(self) -> None:
        """Validate the exact admitted source epoch used by this axis's plans."""
        session = self.session
        projection = session.source_workspace_projection
        projection.validate_runtime_metadata_projection(axis_id=session.axis_id)

    def validate_sequential_components_for_session(self) -> None:
        session = self.session
        sequential_components = PipelineCompiler._sequential_components(
            session.global_config
        )
        if sequential_components:
            PipelineCompiler.validate_sequential_components_compatibility(
                session.pipeline.steps,
                list(sequential_components),
            )
