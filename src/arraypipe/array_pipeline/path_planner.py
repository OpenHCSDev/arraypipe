"""
Pipeline path planning - actually reduced duplication.

This version ACTUALLY eliminates duplication instead of adding abstraction theater.
"""
from __future__ import annotations


import logging
from collections import defaultdict
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, Optional

from arraypipe.artifacts.plans import (
    ArtifactOutputPlan,
    ArtifactSpecRef,
    grouped_artifact_path,
)
from arraypipe.axes.axis_declarations import Axis
from arraypipe.axes.axis_filter import StepAxisFilterSet
from arraypipe.axes.component_group_scope import (
    ComponentGroupScope,
    UngroupedScope,
)
from arraypipe.callable.callable_declarations import (
    AxisExecutionScope,
    FunctionStepExecutionScope,
)
from arraypipe.array_callable.compiled_function_pattern import CompiledFunctionPattern
from arraypipe.array_callable.invocation_artifacts import ArtifactDeclarationStepContext
from arraypipe.config.pipeline_config import PathPlanningConfig
from arraypipe.dataset_sources.source_bindings_config import EMPTY_SOURCE_BINDINGS
from arraypipe.dataset_sources.dataset_roots import DatasetRootRule
from arraypipe.array_pipeline.step_plan_components import (
    InputConversionPlan,
    MaterializedOutputPlan,
)
from arraypipe.array_pipeline.artifact_planning import ArtifactGraph
from arraypipe.array_pipeline.compilation_session import (
    CompilationSession,
)
from arraypipe.array_pipeline.path_planner_artifact_stage import PathPlannerArtifactStage
from arraypipe.dataset_sources.source_binding_declarations import SourceBindingDeclarationsMixin
from arraypipe.array_pipeline.path_planner_execution_groups import (
    ArtifactPlanMaps,
    PathPlannerComponentScopes,
    PathPlannerExecutionGroups,
)
from arraypipe.dataset_sources.source_binding_plans import CompiledSourceBindingPlan

from arraypipe.steps.abstract import AbstractStep



logger = logging.getLogger(__name__)


def _require_output_dir_suffix(path_config: Any) -> str:
    if not path_config.output_dir_suffix:
        raise ValueError(
            "output_dir_suffix cannot be None or empty. "
            "Results must always use output dataset path, not input dataset path. "
            f"Config: {path_config}"
        )
    return path_config.output_dir_suffix


@dataclass(frozen=True)
class PathPlannerMaterializationStage:
    """Input conversion and materialized-output planning stage."""

    planner: PathPlanner

    def materialized_output_dir_for_step(
        self,
        step: AbstractStep,
        step_index: int,
    ) -> Optional[Path]:
        """Resolve optional per-step materialization output directory."""
        materialization_config = step.step_materialization_config
        if not materialization_config or not materialization_config.enabled:
            return None

        step_axis_filters = self.planner.ctx.step_axis_filters.get(
            step_index,
            StepAxisFilterSet.empty(),
        )
        if not step_axis_filters.allows(materialization_config, self.planner.ctx.axis_id):
            logger.debug(
                "Skipping materialization for step %s, axis %s (filtered out)",
                step.name,
                self.planner.ctx.axis_id,
            )
            return None

        return self.planner.paths.build_output_path(materialization_config)

    def input_conversion_plan_for_step(
        self,
        step_index: int,
        input_dir: Path,
    ) -> Optional[InputConversionPlan]:
        """Resolve optional compiler-provided or config-provided input conversion."""
        existing_plan = self.planner.plans[step_index].input_conversion
        if existing_plan is not None:
            return existing_plan

        output_dir = self.planner.paths.input_conversion_output_path(step_index)
        if output_dir is None:
            return None

        return InputConversionPlan(
            output_dir=output_dir,
            backend=self.planner.vfs.materialization_backend.backend.value,
            uses_virtual_workspace=False,
            original_subdir=input_dir.name,
        )

    def apply_materialization_plan(
        self,
        step: AbstractStep,
        step_index: int,
        materialized_output_dir: Optional[Path],
    ) -> None:
        """Attach optional materialization path fields to a step plan."""
        if not materialized_output_dir:
            return

        materialization_config = step.step_materialization_config
        materialized_dataset_root = self.planner.paths.build_output_dataset_root(
            self.planner.dataset_root,
            materialization_config,
            is_per_step_materialization=False,
        )
        self.planner.plans[step_index].materialized_output = MaterializedOutputPlan(
            output_dir=materialized_output_dir,
            backend=self.planner.vfs.materialization_backend.backend.value,
            dataset_root=str(materialized_dataset_root),
            sub_dir=materialization_config.sub_dir,
            analysis_results_dir=str(
                self.planner.paths.analysis_results_dir_for(materialized_output_dir)
            ),
        )
        self.planner.plans[step_index].materialization_config = materialization_config

    def apply_input_conversion_plan(
        self,
        step_index: int,
        input_conversion_plan: InputConversionPlan,
    ) -> None:
        """Attach an input conversion plan to a step plan."""
        self.planner.plans[step_index].input_conversion = input_conversion_plan


@dataclass(frozen=True)
class PathPlannerValidationStage:
    """Connectivity and materialization path validation stage."""

    planner: PathPlanner

    def validate(self) -> None:
        """Validate connectivity and materialization paths."""
        for i in range(1, self.planner.session.step_count):
            curr = self.planner.session.pipeline.steps[i]
            dependency = self.planner.plans[i].main_input_dependency
            dependency.validate_connectivity(
                step_name=curr.name,
                step_plan=self.planner.plans[i],
                plans=self.planner.plans,
                steps=self.planner.session.pipeline.steps,
            )

        self.validate_materialization_paths()

    def validate_materialization_paths(self) -> None:
        """Validate and resolve materialization path collisions."""
        global_path = self.planner.paths.build_output_path(self.planner.cfg)

        mat_steps = [
            (
                step,
                self.planner.plans[i].pipeline_position or i,
                self.planner.paths.build_output_path(step.step_materialization_config),
            )
            for i, step in enumerate(self.planner.session.pipeline.steps)
            if step.step_materialization_config and step.step_materialization_config.enabled
        ]

        path_groups = defaultdict(list)
        for step, pos, path in mat_steps:
            if path == global_path:
                self.resolve_and_update_paths(step, pos, path, "main flow")
            else:
                path_groups[str(path)].append((step, pos, path))

        for path_key, step_list in path_groups.items():
            if len(step_list) > 1:
                for step, pos, path in step_list:
                    self.resolve_and_update_paths(step, pos, path, f"pos {pos}")

    def resolve_and_update_paths(
        self,
        step: AbstractStep,
        position: int,
        original_path: Path,
        conflict_type: str,
    ) -> None:
        """Resolve path conflict by updating the compiled plan only."""
        del original_path, conflict_type
        materialization_config = step.step_materialization_config

        original_sub_dir = materialization_config.sub_dir
        new_sub_dir = f"{original_sub_dir}_step{position}"

        from dataclasses import replace

        updated_config = replace(materialization_config, sub_dir=new_sub_dir)

        resolved_path = self.planner.paths.build_output_path(updated_config)
        resolved_analysis_results_dir = self.planner.paths.analysis_results_dir_for(
            resolved_path
        )

        if step_plan := self.planner.plans.get(position):
            step_plan.update_materialized_output_location(
                output_dir=resolved_path,
                sub_dir=new_sub_dir,
                analysis_results_dir=str(resolved_analysis_results_dir),
                materialization_config=updated_config,
            )


@dataclass(frozen=True)
class PathPlannerPathAuthority:
    """Path and grouped-artifact expansion authority for compiled step plans."""

    planner: PathPlanner

    @staticmethod
    def build_output_dataset_root(
        dataset_root: Path,
        path_config,
        is_per_step_materialization: bool = False,
    ) -> Path:
        """Build output dataset root directory directly from configuration components.

        Results always use the output dataset path so metadata remains colocated with
        processed outputs instead of the original input directory.
        """
        del is_per_step_materialization

        output_dir_suffix = _require_output_dir_suffix(path_config)

        return Path(
            _cached_output_dataset_root(
                str(dataset_root),
                path_config.global_output_folder_str(),
                output_dir_suffix,
            )
        )

    @staticmethod
    def paths_by_group(
        base_path: str,
        group_scope: ComponentGroupScope,
    ) -> Dict[Optional[str], str]:
        """Expand one artifact path into per-execution-group artifact paths."""
        return dict(
            _cached_paths_by_group(base_path, group_scope.component, group_scope.keys)
        )

    @staticmethod
    def analysis_results_dir_for(image_dir: Path) -> Path:
        """Return the analysis-results sibling directory for an image directory."""
        return Path(_cached_analysis_results_dir_for(str(image_dir)))

    def build_output_path(
        self,
        path_config: PathPlanningConfig | None = None,
    ) -> Path:
        """Build complete output path: dataset_root + sub_dir."""
        config = path_config or self.planner.cfg
        output_dir_suffix = _require_output_dir_suffix(config)
        return Path(
            _cached_output_path(
                str(self.planner.dataset_root),
                config.global_output_folder_str(),
                output_dir_suffix,
                config.sub_dir,
            )
        )

    def input_conversion_output_path(self, step_index: int) -> Optional[Path]:
        """Get input conversion output path if config exists."""
        config = self.planner.plans[step_index].input_conversion_config
        return None if config is None else self.build_output_path(config)

    def results_path(self) -> Path:
        """Get analysis results path from global pipeline configuration."""
        path = self.planner.session.global_config.materialization_results_path
        output_dir_suffix = _require_output_dir_suffix(self.planner.cfg)
        return Path(
            _cached_results_path(
                str(self.planner.dataset_root),
                (
                    None
                    if self.planner.cfg.global_output_folder is None
                    else str(self.planner.cfg.global_output_folder)
                ),
                output_dir_suffix,
                str(path),
            )
        )

    def artifact_path(
        self,
        name: str,
        step_index: int,
        *,
        execution_scope: FunctionStepExecutionScope,
    ) -> Path:
        """Return the canonical storage path for one compiled artifact output."""

        filename = (
            f"{name}_step{step_index}.pkl"
            if execution_scope.spans_dataset
            else PipelinePathPlanner._build_axis_filename(
                self.planner.ctx.axis_id,
                name,
                step_index=step_index,
            )
        )
        return self.results_path() / filename


@dataclass(frozen=True)
class PathPlannerStepAssemblyStage:
    """Per-step dependency, directory, and compiled-plan assembly stage."""

    planner: PathPlanner

    def plan_step(self, step: AbstractStep, step_index: int) -> None:
        """Plan one step's directories, artifacts, and executable pattern."""
        self.planner.plans[step_index].step_scope_id = (
            self.planner.session.pipeline.step_scope_ids[step_index]
        )
        pipeline = self.planner.session.pipeline
        self.planner.artifact_context = pipeline.artifact_contexts[step_index]
        declarations = pipeline.artifact_graphs[step_index]
        func_pattern = declarations.pattern
        contracts = (
            () if func_pattern is None
            else tuple(item.contract for item in func_pattern.iter_items())
        )
        execution_scope = FunctionStepExecutionScope.require_uniform(contracts)
        main_input_dependency = declarations.main_input_dependency
        contract_source_bindings = declarations.source_binding_plan
        if contract_source_bindings.binding_declarations:
            fields = step.source_bindings.metadata_fields_for_literal_types(
                self.planner.session.source_literal_field_types
            )
            if fields != contract_source_bindings.metadata_fields:
                contract_source_bindings = replace(
                    contract_source_bindings, metadata_fields=fields
                )
        input_component_scopes = self.input_component_scopes(main_input_dependency)
        input_dir, output_dir = self.step_io_dirs(main_input_dependency, step_index)
        group_scope = (
            UngroupedScope()
            if execution_scope.spans_dataset
            else self.planner.execution_groups.get_execution_groups(
                step,
                input_component_scopes,
                source_bindings=contract_source_bindings,
                contracts=contracts,
            )
        )
        artifact_maps = self.planner.artifacts.compile_plan_maps(
            step,
            step_index,
            declarations,
            group_scope,
            execution_scope,
            contract_source_bindings,
        )

        compiled_pattern = step.build_compiled_function_pattern(
            self.planner.artifacts,
            step_index,
            artifact_maps,
            declarations,
        )
        self.update_core_step_plan(
            step,
            step_index,
            main_input_dependency,
            input_dir,
            output_dir,
            artifact_maps,
            compiled_pattern,
        )
        self.planner.materialization.apply_materialization_plan(
            step,
            step_index,
            self.planner.materialization.materialized_output_dir_for_step(step, step_index),
        )
        input_conversion_plan = (
            self.planner.materialization.input_conversion_plan_for_step(
                step_index,
                input_dir,
            )
        )
        if input_conversion_plan is not None:
            self.planner.materialization.apply_input_conversion_plan(
                step_index,
                input_conversion_plan,
            )
        self.planner.main_flow_component_scopes[step_index] = (
            input_component_scopes
            if compiled_pattern is None
            else input_component_scopes.output_after(
                step,
                artifact_maps.group_scope,
                compiled_pattern,
            )
        )

    def input_component_scopes(
        self,
        main_input_dependency: StepInputDependency,
    ) -> PathPlannerComponentScopes:
        """Return component scopes visible on a step's main-flow input branch."""
        source_step_index = main_input_dependency.predecessor_step_index()
        if source_step_index is None:
            return PathPlannerComponentScopes.empty()
        return self.planner.main_flow_component_scopes.get(
            source_step_index,
            PathPlannerComponentScopes.empty(),
        )

    def update_core_step_plan(
        self,
        step: AbstractStep,
        step_index: int,
        main_input_dependency: StepInputDependency,
        input_dir: Path,
        output_dir: Path,
        artifact_maps: ArtifactPlanMaps,
        compiled_function_pattern: CompiledFunctionPattern | None,
    ) -> None:
        """Write the always-present path and artifact planning fields."""
        main_dataset_root = self.planner.paths.build_output_dataset_root(
            self.planner.dataset_root,
            self.planner.cfg,
            is_per_step_materialization=False,
        )
        step_plan = self.planner.plans[step_index]
        step_plan.input_dir = input_dir
        step_plan.output_dir = output_dir
        step_plan.output_dataset_root = str(main_dataset_root)
        step_plan.sub_dir = self.planner.cfg.sub_dir
        step_plan.analysis_results_dir = str(self.planner.paths.results_path())
        step_plan.pipeline_position = step_index
        step_plan.input_source = self.input_source(step)
        step_plan.group_by = PathPlannerExecutionGroups.normalized_group_by(step)
        step_plan.main_input_dependency = main_input_dependency
        step_plan.artifact_inputs = artifact_maps.inputs
        step_plan.artifact_outputs = artifact_maps.outputs
        step_plan.future_artifact_inputs = self.planner.future_artifact_inputs[step_index]
        step_plan.execution_group_scope = artifact_maps.group_scope
        step_plan.compiled_function_pattern = compiled_function_pattern
        step_plan.source_binding_plan = artifact_maps.source_binding_plan
        step_plan.source_universe_plan = artifact_maps.source_universe_plan

    def main_input_dependency(
        self,
        step: AbstractStep,
        step_index: int,
        *,
        declarations: ArtifactGraph = ArtifactGraph(),
        execution_scope: FunctionStepExecutionScope = AxisExecutionScope(),
        source_bindings: StepSourceBindingsConfig | CompiledSourceBindingPlan = EMPTY_SOURCE_BINDINGS,
    ) -> StepInputDependency:
        """Resolve the explicit main-input edge for one step."""
        existing_plan = self.planner.plans.get(step_index)
        if existing_plan is not None:
            for existing_dependency in existing_plan.main_input_dependency.resolved_tuple():
                return existing_dependency

        previous = self.planner.plans.get(step_index - 1)
        return declarations.resolve_main_input_dependency(
            step,
            step_index,
            execution_scope=execution_scope,
            source_bindings=source_bindings,
            context=self.planner.artifact_context,
            declared=self.planner.declared,
            step_scope_ids={
                index: plan.step_scope_id for index, plan in self.planner.plans.items()
            },
            previous_dependency=(
                None if previous is None else previous.main_input_dependency
            ),
            previous_preserves_input_main_flow=(
                previous is not None and previous.preserves_input_main_flow()
            ),
        )

    def step_io_dirs(
        self,
        main_input_dependency: StepInputDependency,
        step_index: int,
    ) -> tuple[Path, Path]:
        """Resolve read/write directories for one step."""
        plan = self.planner.plans.get(step_index)
        input_dir = (
            plan.resolve_input_dir(
                lambda: main_input_dependency.default_input_dir(self.planner)
            )
            if plan is not None
            else main_input_dependency.default_input_dir(self.planner)
        )
        output_dir = (
            plan.resolve_output_dir(
                lambda: main_input_dependency.default_output_dir(
                    self.planner, input_dir
                )
            )
            if plan is not None
            else main_input_dependency.default_output_dir(self.planner, input_dir)
        )

        return input_dir, output_dir

    @staticmethod
    def input_source(step: AbstractStep) -> str:
        """Get input source string."""
        return step.processing_config.input_source.stage_label


# ===== PATH PLANNING (NO duplication) =====


class PathPlanner:
    """Minimal path planner with zero duplication."""

    execution_groups: PathPlannerExecutionGroups
    paths: PathPlannerPathAuthority
    artifacts: PathPlannerArtifactStage
    materialization: PathPlannerMaterializationStage

    def __init__(
        self,
        session: CompilationSession,
    ):
        self.session = session
        self.ctx = session.context
        self.cfg = session.global_config.path_planning_config
        self.vfs = session.global_config.vfs_config
        self.plans: dict[int, CompiledStepPlan] = session.plans
        self.declared: dict[ArtifactSpecRef, ArtifactOutputPlan] = {}
        self.orchestrator = session.orchestrator
        self.future_artifact_inputs = session.pipeline.future_artifact_inputs
        self.artifact_context = ArtifactDeclarationStepContext.empty()
        self.main_flow_component_scopes: dict[int, PathPlannerComponentScopes] = {}
        self.execution_groups = PathPlannerExecutionGroups(self)
        self.paths = PathPlannerPathAuthority(self)
        self.artifacts = PathPlannerArtifactStage(self)
        self.materialization = PathPlannerMaterializationStage(self)
        self.validation = PathPlannerValidationStage(self)
        self.steps = PathPlannerStepAssemblyStage(self)

        # Initial input determination (once)
        self.initial_input = self.ctx.require_input_dir()
        self.session.require_dataset_scope()

    @property
    def dataset_root(self) -> Path:
        return self.session.require_dataset_scope().path

    def declared_producer_for(
        self,
        ref: ArtifactSpecRef,
    ) -> ArtifactOutputPlan | None:
        return self.declared.get(ref.for_plan_type(ArtifactOutputPlan))

    def declared_producer_group_scope(
        self,
        ref: ArtifactSpecRef,
    ) -> ComponentGroupScope | None:
        producer = self.declared_producer_for(ref)
        return None if producer is None else producer.group_scope

    def declared_producer_relation_scope(
        self,
        ref: ArtifactSpecRef,
        component: type[Axis],
    ) -> ComponentGroupScope | None:
        producer = self.declared_producer_for(ref)
        return None if producer is None else producer.relation_scope(component)

    def has_bound_or_main_flow_source(
        self,
        ref: ArtifactSpecRef,
        source_bindings: SourceBindingDeclarationsMixin,
    ) -> bool:
        return (
            source_bindings.binding_for_artifact_ref(ref) is not None
            or self.artifact_context.main_flow_artifacts.by_ref(ref) is not None
        )

    def can_resolve_metadata_artifact(self, artifact_name: str) -> bool:
        source_handler = self.ctx.source_handler
        return (
            source_handler is not None
            and source_handler.can_resolve_metadata_artifact(artifact_name)
        )

    def available_artifact_producer_scope(
        self,
        spec: Any,
        component: type[Axis] | None,
    ) -> ComponentGroupScope | None:
        context_producer = self.artifact_context.available_artifact_producer_for(spec)
        if context_producer is None:
            return None
        return self.execution_groups.context_producer_scope(
            context_producer,
            source_component=component,
        )

    def plan(self) -> dict[int, CompiledStepPlan]:
        """Plan all paths with zero duplication."""
        for i, step in enumerate(self.session.pipeline.steps):
            self.steps.plan_step(step, i)

        self.validation.validate()

        # Set output_dataset_root and sub_dir for metadata writing
        if self.session.step_count:
            self.ctx.output_dataset_root = self.paths.build_output_dataset_root(
                self.dataset_root,
                self.cfg,
                is_per_step_materialization=False,
            )
            self.ctx.sub_dir = self.cfg.sub_dir

        return self.plans


# ===== PUBLIC API =====


class PipelinePathPlanner:
    """Public API matching original interface."""

    @staticmethod
    def prepare_pipeline_paths(
        session: CompilationSession,
    ) -> Dict:
        """Prepare path plans for an already resolved compilation session."""
        return PathPlanner(session).plan()

    @staticmethod
    def build_output_dataset_root(
        dataset_root: Path,
        path_config,
        is_per_step_materialization: bool = False,
    ) -> Path:
        """Build output dataset root from configuration components."""
        return PathPlannerPathAuthority.build_output_dataset_root(
            dataset_root,
            path_config,
            is_per_step_materialization=is_per_step_materialization,
        )

    @staticmethod
    def _build_axis_filename(
        axis_id: str, key: str, extension: str = "pkl", *, step_index: int
    ) -> str:
        """Build standardized axis-based filename with step index."""
        return _cached_axis_filename(axis_id, key, extension, step_index)


@lru_cache(maxsize=65536)
def _cached_output_dataset_root(
    dataset_root: str,
    global_output_folder: str | None,
    output_dir_suffix: str,
) -> str:
    """Return the output dataset root for one normalized path config."""

    path = Path(dataset_root)
    base = DatasetRootRule.for_dataset(dataset_root).output_base(
        path, global_output_folder
    )
    return str(base / f"{path.name}{output_dir_suffix}")


@lru_cache(maxsize=65536)
def _cached_output_path(
    dataset_root: str,
    global_output_folder: str | None,
    output_dir_suffix: str,
    sub_dir: str,
) -> str:
    """Return the configured image output path for one normalized path config."""
    return str(
        Path(
            _cached_output_dataset_root(
                dataset_root,
                global_output_folder,
                output_dir_suffix,
            )
        )
        / sub_dir
    )


@lru_cache(maxsize=65536)
def _cached_results_path(
    dataset_root: str,
    global_output_folder: str | None,
    output_dir_suffix: str,
    materialization_results_path: str,
) -> str:
    """Return the artifact results path for one normalized path config."""
    results_path = Path(materialization_results_path)
    output_dataset_root = Path(
        _cached_output_dataset_root(
            dataset_root,
            global_output_folder,
            output_dir_suffix,
        )
    )
    results_path = (output_dataset_root / results_path).resolve()
    try:
        relative_results = results_path.relative_to(output_dataset_root.resolve())
    except ValueError as error:
        raise ValueError(
            "materialization_results_path must be inside the output plate root "
            f"{output_dataset_root}; got {results_path}."
        ) from error
    # Preserve the compiled plate spelling, including a symlinked ancestor:
    # persistence projects addresses relative to that same lexical authority.
    return str(output_dataset_root / relative_results)


@lru_cache(maxsize=131072)
def _cached_axis_filename(
    axis_id: str,
    key: str,
    extension: str,
    step_index: int,
) -> str:
    """Return the standard artifact filename for one axis/output/step."""
    return f"{axis_id}_{key}_step{step_index}.{extension}"


@lru_cache(maxsize=65536)
def _cached_paths_by_group(
    base_path: str,
    group_axis: type[Axis] | None,
    group_keys: tuple[str | None, ...],
) -> tuple[tuple[str | None, str], ...]:
    """Return immutable grouped-path items for cache-safe reuse."""
    return tuple(
        (
            group_key,
            (
                base_path
                if group_key is None
                else grouped_artifact_path(base_path, group_axis, group_key)
            ),
        )
        for group_key in group_keys
    )


ANALYSIS_RESULTS_DIR_SUFFIX = "_results"
"""Appended to an image directory's name to name its analysis-results sibling."""


@lru_cache(maxsize=8192)
def _cached_analysis_results_dir_for(image_dir: str) -> str:
    """Return cached analysis-results sibling path for one image directory."""
    path = Path(image_dir)
    return str(path.parent / f"{path.name}{ANALYSIS_RESULTS_DIR_SUFFIX}")
