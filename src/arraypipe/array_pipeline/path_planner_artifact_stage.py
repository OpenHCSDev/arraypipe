"""Artifact declaration and I/O planning stage composed from focused planning stages."""

from __future__ import annotations

from dataclasses import dataclass

from arraypipe.artifacts.plans import ArtifactOutputPlan
from arraypipe.axes.component_group_scope import ComponentGroupScope
from arraypipe.axes.component_set import ComponentSet
from arraypipe.callable.callable_declarations import (
    AxisExecutionScope,
    FunctionStepExecutionScope,
)
from arraypipe.dataset_sources.source_bindings_config import (
    EMPTY_SOURCE_BINDINGS,
    StepSourceBindingsConfig,
)
from arraypipe.array_pipeline.artifact_planning import ArtifactGraph
from arraypipe.array_pipeline.path_planner_artifact_io import PathPlannerArtifactIoStage
from arraypipe.array_pipeline.path_planner_execution_groups import (
    ArtifactPlanMaps,
    PathPlannerExecutionGroups,
)
from arraypipe.array_pipeline.path_planner_invocation_edges import (
    PathPlannerInvocationEdgesStage,
)
from arraypipe.dataset_sources.source_binding_plans import (
    CompiledSourceBindingPlan,
    CompiledSourceUniversePlan,
)
from arraypipe.steps.abstract import AbstractStep


@dataclass(frozen=True)
class PathPlannerArtifactStage(
    PathPlannerInvocationEdgesStage,
    PathPlannerArtifactIoStage,
):
    """Artifact declaration and I/O planning with inherited metadata binding."""

    def compile_plan_maps(
        self,
        step: AbstractStep,
        step_index: int,
        declarations: ArtifactGraph,
        group_scope: ComponentGroupScope,
        execution_scope: FunctionStepExecutionScope = AxisExecutionScope(),
        source_bindings: StepSourceBindingsConfig | CompiledSourceBindingPlan = EMPTY_SOURCE_BINDINGS,
    ) -> ArtifactPlanMaps:
        """Compile artifact declarations into runtime I/O maps."""
        step_name = step.name
        group_by = PathPlannerExecutionGroups.normalized_group_by(step)
        source_binding_plan = source_bindings.compiled_plan_for_map(
            realized_source_metadata=self.planner.session.realized_source_metadata,
        )
        source_universe_plan = CompiledSourceUniversePlan.from_source_binding_plan(
            source_binding_plan
        )
        consumer_variable_components = ComponentSet.of(
            step.processing_config.variable_components or ()
        )
        artifact_inputs = self.process_artifact_inputs(
            declarations,
            step_index,
            consumer_scope=group_scope,
            source_bindings=source_bindings,
            variable_components=consumer_variable_components,
            step_name=step_name,
            execution_scope=execution_scope,
        )
        relation_source_scopes = self.relation_source_scopes_by_ref(
            declarations,
            artifact_inputs,
            group_scope=group_scope,
            source_bindings=source_bindings,
            group_by=group_by,
        )
        output_relation_source_scopes = self.output_relation_source_scopes_by_ref(
            declarations,
            relation_source_scopes,
        )
        output_groups = self.output_groups_from_declared_relations(
            declarations,
            group_scope=group_scope,
            relation_source_scopes=output_relation_source_scopes,
            consumer_variable_components=consumer_variable_components,
            step_index=step_index,
            step_name=step_name,
        )
        artifact_outputs = self.process_artifact_outputs(
            declarations,
            step_index,
            output_groups,
            execution_scope=execution_scope,
            artifact_inputs=artifact_inputs,
            relation_source_scopes=output_relation_source_scopes,
            source_bindings=source_bindings,
            variable_components=consumer_variable_components,
            step_name=step_name,
        )
        artifact_inputs = {
            input_ref: (
                self._producer_artifact_input_plan(
                    input_plan.ref().for_plan_type(ArtifactOutputPlan),
                    declarations.inputs[input_ref],
                    step_index,
                    step_name,
                )
                if input_plan.source_step_id == step_index
                else input_plan
            )
            for input_ref, input_plan in artifact_inputs.items()
        }
        relation_source_scopes = self.relation_source_scopes_by_ref(
            declarations,
            artifact_inputs,
            group_scope=group_scope,
            source_bindings=source_bindings,
            group_by=group_by,
        )
        return ArtifactPlanMaps(
            declarations=declarations,
            group_scope=group_scope,
            inputs=artifact_inputs,
            outputs=artifact_outputs,
            relation_source_scopes=relation_source_scopes,
            source_binding_plan=source_binding_plan,
            source_universe_plan=source_universe_plan,
        )
