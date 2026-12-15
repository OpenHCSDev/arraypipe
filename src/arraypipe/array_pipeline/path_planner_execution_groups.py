from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Protocol

from arraypipe.artifacts.plans import (
    ArtifactInputPlan,
    ArtifactOutputPlan,
    ArtifactSpecRef,
)
from arraypipe.axes.axis_declarations import (
    Axis,
    AxisFamily,
    GroupingDeclaration,
    Ungrouped,
)
from arraypipe.axes.component_group_scope import (
    ComponentGroupScope,
    DynamicGroupScope,
    UngroupedScope,
)
from arraypipe.axes.component_set import ComponentSet
from arraypipe.array_callable.callable_contract import CallableContract
from arraypipe.callable.callable_declarations import FunctionStepExecutionScope
from arraypipe.array_callable.compiled_function_pattern import CompiledFunctionPattern
from arraypipe.array_callable.function_pattern_normalization import normalize_function_pattern
from arraypipe.array_callable.invocation_artifacts import (
    ArtifactDeclarationStepContext,
    pipeline_input_artifacts,
)
from arraypipe.array_pipeline.compiled_step_plan import CompiledStepPlan
from arraypipe.array_pipeline.artifact_declarations import ArtifactProducer
from arraypipe.array_pipeline.artifact_planning import ArtifactGraph
from arraypipe.array_pipeline.compilation_session import CompilationSession
from arraypipe.array_pipeline.funcstep_contract_validator import FuncStepContractValidator
from arraypipe.dataset_sources.source_binding_declarations import (
    SourceBindingDeclarationsMixin,
    source_binding_group_keys_for_group_by,
)
from arraypipe.dataset_sources.source_binding_plans import (
    CompiledSourceBindingPlan,
    CompiledSourceUniversePlan,
)
from arraypipe.steps.abstract import AbstractStep
from arraypipe.array_steps.function_step import FunctionStep

logger = logging.getLogger(__name__)


PlannerGroupKey = str | None


PathPlannerStepDisplayName = str | int


class PathPlannerPathsHost(Protocol):
    """Path authority surface consumed by path-planning artifact stages."""

    @staticmethod
    def paths_by_group(
        base_path: str,
        group_scope: ComponentGroupScope,
    ) -> Dict[Optional[str], str]: ...

    def artifact_path(
        self,
        name: str,
        step_index: int,
        *,
        execution_scope: FunctionStepExecutionScope,
    ) -> Path: ...


class PathPlannerHost(Protocol):
    """Shared planner state accessed by path-planning stage helpers."""

    session: CompilationSession
    ctx: Any
    plans: dict[int, CompiledStepPlan]
    declared: dict[ArtifactSpecRef, ArtifactOutputPlan]
    orchestrator: Any
    future_artifact_inputs: Any
    artifact_context: ArtifactDeclarationStepContext
    execution_groups: PathPlannerExecutionGroups

    @property
    def paths(self) -> PathPlannerPathsHost: ...

    def declared_producer_for(
        self,
        ref: ArtifactSpecRef,
    ) -> ArtifactOutputPlan | None: ...

    def declared_producer_group_scope(
        self,
        ref: ArtifactSpecRef,
    ) -> ComponentGroupScope | None: ...

    def declared_producer_relation_scope(
        self,
        ref: ArtifactSpecRef,
        component: type[Axis],
    ) -> ComponentGroupScope | None: ...

    def has_bound_or_main_flow_source(
        self,
        ref: ArtifactSpecRef,
        source_bindings: SourceBindingDeclarationsMixin,
    ) -> bool: ...

    def can_resolve_metadata_artifact(self, artifact_name: str) -> bool: ...

    def available_artifact_producer_scope(
        self,
        spec: Any,
        component: type[Axis] | None,
    ) -> ComponentGroupScope | None: ...


@dataclass(frozen=True)
class PathPlannerComponentScopes:
    """Component value scopes carried by the main-flow image branch."""

    scopes: Mapping[type[Axis], ComponentGroupScope]

    @classmethod
    def empty(cls) -> PathPlannerComponentScopes:
        return cls({})

    def scope_for_group_by(
        self,
        group_by: type[GroupingDeclaration],
    ) -> ComponentGroupScope | None:
        group_by_component = self.component_from_group_by(group_by)
        if group_by_component is None:
            return UngroupedScope()
        return self.scopes.get(group_by_component)

    def output_after(
        self,
        step: AbstractStep,
        execution_scope: ComponentGroupScope,
        compiled_pattern: CompiledFunctionPattern,
    ) -> PathPlannerComponentScopes:
        return step.advance_component_scopes(self, execution_scope, compiled_pattern)

    def advance_for_compiled_pattern(
        self,
        step: AbstractStep,
        execution_scope: ComponentGroupScope,
        compiled_pattern: CompiledFunctionPattern,
    ) -> PathPlannerComponentScopes:
        if compiled_pattern.preserves_input_main_flow():
            return self
        scopes = dict(self.scopes)
        variable_components = tuple(step.processing_config.variable_components or ())
        for component in variable_components:
            scopes.pop(component, None)
            if compiled_pattern.collapses_input_plane_axis():
                scopes[component] = UngroupedScope()
        group_by = PathPlannerExecutionGroups.normalized_group_by(step)
        group_by_component = self.component_from_group_by(group_by)
        if group_by_component is None:
            return PathPlannerComponentScopes(scopes)
        if (
            group_by_component not in variable_components
            and execution_scope.as_grouped()
        ):
            scopes[group_by_component] = execution_scope
        return PathPlannerComponentScopes(scopes)

    @staticmethod
    def component_from_group_by(
        group_by: type[GroupingDeclaration],
    ) -> type[Axis] | None:
        grouping_axes = group_by.grouping_axes()
        return grouping_axes[0] if grouping_axes else None

    @classmethod
    def resolve_grouping_component(
        cls,
        group_by: type[GroupingDeclaration],
        *,
        base_component: type[Axis] | None = None,
    ) -> type[Axis] | None:
        if base_component is not None:
            return base_component
        group_component = cls.component_from_group_by(group_by)
        return (
            None
            if group_component is None
            else AxisFamily.active().require(group_component)
        )

    @staticmethod
    def project_lineage_scopes(
        scopes: Sequence[ComponentGroupScope],
        consumer_scope: ComponentGroupScope,
        consumer_variable_components: ComponentSet,
    ) -> tuple[ComponentGroupScope, ...]:
        return tuple(
            scope.output_lineage_scope(
                consumer_scope,
                consumer_variable_components,
            )
            for scope in scopes
        )


@dataclass(frozen=True)
class ArtifactPlanMaps:
    """Compiled artifact I/O maps for one step."""

    declarations: ArtifactGraph
    group_scope: ComponentGroupScope
    inputs: dict[ArtifactSpecRef, ArtifactInputPlan]
    outputs: dict[ArtifactSpecRef, ArtifactOutputPlan]
    relation_source_scopes: Mapping[ArtifactSpecRef, ComponentGroupScope]
    source_binding_plan: CompiledSourceBindingPlan
    source_universe_plan: CompiledSourceUniversePlan


@dataclass(frozen=True)
class PathPlannerExecutionGroups:
    """Execution-group discovery stage for path planning."""

    planner: PathPlannerHost

    def context_producer_scope(
        self,
        producer: ArtifactProducer,
        *,
        source_component: type[Axis] | None,
    ) -> ComponentGroupScope:
        """Resolve producer groups against their own compiled axis authority."""

        output_plan = self.planner.declared.get(
            producer.spec.ref().for_plan_type(ArtifactOutputPlan)
        )
        if output_plan is not None:
            return (
                output_plan.group_scope
                if source_component is None
                else output_plan.relation_scope(source_component)
            )
        if (scope := producer.compiled_step_scope(self.planner.plans)) is not None:
            return scope
        if producer.spec.ref() not in {spec.ref() for spec in pipeline_input_artifacts()}:
            return ComponentGroupScope.of(
                producer.groups, component=source_component
            )
        if source_component is None:
            return UngroupedScope()
        return self._scope_for_component_keys(
            source_component,
            self._orchestrator_component_keys(source_component),
        )

    def get_execution_groups(
        self,
        step: AbstractStep,
        input_component_scopes: PathPlannerComponentScopes | None = None,
        *,
        source_bindings: SourceBindingDeclarationsMixin | None = None,
        contracts: Sequence[CallableContract] = (),
    ) -> ComponentGroupScope:
        """Determine which component groups this step will execute for."""
        return step.resolve_execution_groups(
            self,
            input_component_scopes,
            source_bindings=source_bindings,
            contracts=contracts,
            default_scope=UngroupedScope(),
        )

    def _function_step_execution_groups(
        self,
        step: FunctionStep,
        input_component_scopes: PathPlannerComponentScopes | None = None,
        *,
        source_bindings: SourceBindingDeclarationsMixin | None = None,
        contracts: Sequence[CallableContract] = (),
    ) -> ComponentGroupScope:
        func_pattern = normalize_function_pattern(step.func)
        group_by = self.normalized_group_by(step)
        if func_pattern.is_grouped:
            grouped_scope = ComponentGroupScope.of(
                func_pattern.source_group_keys,
                component=self.execution_component_for_dict_pattern(
                    group_by,
                    step.name,
                ),
            )
            logger.debug("Dict function pattern groups: %s", grouped_scope.keys)
            return grouped_scope

        component_scopes = (
            PathPlannerComponentScopes.empty()
            if input_component_scopes is None
            else input_component_scopes
        )
        artifact_owned = bool(contracts) and all(
            contract.invocation_domain_inputs for contract in contracts
        )
        if artifact_owned:
            source_bindings = (
                step.source_bindings if source_bindings is None else source_bindings
            ).for_artifact_refs(
                spec.ref()
                for contract in contracts
                for spec in contract.invocation_domain_inputs
            )
        scope: ComponentGroupScope | None = component_scopes.scope_for_group_by(
            group_by,
        )
        if scope is None:
            source_scope = self.source_binding_scope_for_group_by(
                step,
                group_by,
                source_bindings=source_bindings,
            )
            scope = (
                source_scope
                if source_scope.as_grouped()
                else self.dynamic_execution_scope_for_group_by(step, group_by)
            )
        if artifact_owned:
            scope = self.artifact_owned_execution_scope(
                step,
                contracts,
                consumer_scope=scope,
            )
            logger.debug(
                "Artifact-managed FunctionStep groups for %s: %s",
                step.name,
                scope.keys,
            )
            return scope
        logger.debug("FunctionStep groups for %s: %s", step.name, scope.keys)
        return scope

    def artifact_owned_execution_scope(
        self,
        step: AbstractStep,
        contracts: Sequence[CallableContract],
        *,
        consumer_scope: ComponentGroupScope,
    ) -> ComponentGroupScope:
        """Resolve invocation groups from their declared input-domain owners."""

        owner_specs = tuple(
            dict.fromkeys(
                spec
                for contract in contracts
                for spec in contract.invocation_domain_inputs
            )
        )
        if not owner_specs:
            raise ValueError(
                f"Artifact-owned FunctionStep {step.name!r} declares no "
                "artifact group-scope owner."
            )

        available_artifacts = self.planner.artifact_context.available_artifacts
        contract_source_bindings = step.source_bindings
        group_by = self.normalized_group_by(step)
        normalized_group_component = (
            PathPlannerComponentScopes.resolve_grouping_component(group_by)
        )
        scopes: list[ComponentGroupScope] = []
        for spec in owner_specs:
            producer_scope = (
                self.planner.declared_producer_group_scope(spec.ref())
                if normalized_group_component is None
                else self.planner.declared_producer_relation_scope(
                    spec.ref(),
                    normalized_group_component,
                )
            )
            if producer_scope is not None:
                scopes.append(producer_scope)
                continue

            context_scope = self.planner.available_artifact_producer_scope(
                spec,
                normalized_group_component,
            )
            if context_scope is not None:
                scopes.append(context_scope)
                continue

            has_source_lineage = (
                contract_source_bindings.binding_for_artifact_ref(spec.ref()) is not None
                or available_artifacts.by_name_and_artifact_type(
                    spec.name,
                    spec.artifact_type,
                )
                is not None
            )
            if not has_source_lineage:
                if self.planner.can_resolve_metadata_artifact(spec.name):
                    continue
                if group_by is not Ungrouped:
                    raise ValueError(
                        f"Artifact-owned FunctionStep {step.name!r} cannot "
                        f"resolve group scope for {spec.ref()!r}."
                    )
                scopes.append(UngroupedScope())
                continue

            source_group_keys = (
                ()
                if normalized_group_component is None
                else contract_source_bindings.component_group_keys_for_artifact_specs(
                    normalized_group_component,
                    (spec,),
                    available_artifacts,
                    realized_source_metadata=(
                        self.planner.session.realized_source_metadata
                    ),
                )
            )
            if not source_group_keys and group_by is not Ungrouped:
                raise ValueError(
                    f"Artifact-owned FunctionStep {step.name!r} cannot "
                    f"resolve group scope for {spec.ref()!r}."
                )
            scopes.append(
                ComponentGroupScope.of(
                    source_group_keys,
                    component=normalized_group_component,
                )
                if source_group_keys
                else UngroupedScope()
            )

        if not scopes:
            return consumer_scope

        consumer_variable_components = ComponentSet.of(
            step.processing_config.variable_components or ()
        )
        projected_scopes = PathPlannerComponentScopes.project_lineage_scopes(
            scopes,
            consumer_scope,
            consumer_variable_components,
        )
        execution_scope = ComponentGroupScope.union_compatible(projected_scopes)
        if execution_scope is None:
            raise ValueError(
                f"Artifact-owned FunctionStep {step.name!r} has "
                f"incompatible declared owner scopes {projected_scopes!r}."
            )
        return execution_scope

    @staticmethod
    def _resolve_group_by_axis(
        group_by: type[GroupingDeclaration],
    ) -> type[Axis] | None:
        group_by_component = PathPlannerComponentScopes.component_from_group_by(group_by)
        if group_by_component is None:
            return None
        return AxisFamily.active().require(group_by_component)

    def _orchestrator_component_keys(
        self, component: type[Axis]
    ) -> tuple[str, ...]:
        return tuple(
            self.planner.orchestrator.get_component_keys(
                component,
                resolved_config=self.planner.session.global_config,
            )
        )

    @staticmethod
    def _scope_for_component_keys(
        component: type[Axis],
        source_keys: Sequence[str],
    ) -> ComponentGroupScope:
        if source_keys:
            return ComponentGroupScope.of(source_keys, component=component)
        return DynamicGroupScope(component)

    def dynamic_execution_scope_for_group_by(
        self,
        step: AbstractStep,
        group_by: type[GroupingDeclaration],
    ) -> ComponentGroupScope:
        """Return a typed runtime-discovered scope for a concrete group axis."""
        component = self._resolve_group_by_axis(group_by)
        if component is None:
            return UngroupedScope()
        source_keys = step.processing_config.input_source.source_component_keys(
            lambda: self._orchestrator_component_keys(component)
        )
        return self._scope_for_component_keys(component, source_keys)

    def source_binding_scope_for_group_by(
        self,
        step: AbstractStep,
        group_by: type[GroupingDeclaration],
        *,
        source_bindings: SourceBindingDeclarationsMixin | None = None,
    ) -> ComponentGroupScope:
        """Derive execution groups declared by source-binding component identity."""
        component = self._resolve_group_by_axis(group_by)
        if component is None:
            return UngroupedScope()

        if source_bindings is None:
            source_bindings = step.source_bindings
        if not source_bindings.binding_declarations:
            return UngroupedScope()
        group_keys = source_binding_group_keys_for_group_by(
            source_bindings,
            group_by,
            realized_source_metadata=self.planner.session.realized_source_metadata,
        )
        if not group_keys:
            return UngroupedScope()
        return ComponentGroupScope.of(group_keys, component=component)

    @staticmethod
    def execution_component_for_dict_pattern(
        group_by: type[GroupingDeclaration],
        step_name: str | None,
    ) -> type[Axis]:
        """Return the declared component for dict-pattern runtime dispatch."""
        grouping_axes = group_by.grouping_axes()
        if not grouping_axes:
            raise ValueError(
                f"Step '{step_name}' uses a dict function pattern without a "
                "concrete group_by component. Dict keys are dispatch groups; "
                "Ungrouped is only valid for non-dict function patterns."
            )
        return grouping_axes[0]


    @staticmethod
    def normalized_group_by(step: AbstractStep) -> type[GroupingDeclaration]:
        """Use the same group_by normalization as compiled execution plans."""

        return step.normalized_group_by(FuncStepContractValidator)


@dataclass(frozen=True)
class PathPlannerMetadataArtifactInjection:
    """Shared provider selection and invocation-owned metadata injection."""

    planner: PathPlannerHost

    def metadata_artifact_available(self, artifact_name: str) -> bool:
        """Derive availability from the original source handler owner."""
        return self.planner.ctx.source_handler.can_resolve_metadata_artifact(
            artifact_name
        )

    def inject_metadata(self, graph: ArtifactGraph) -> ArtifactGraph:
        """Inject values once; compiled metadata edges reference these kwargs."""
        pattern = graph.pattern
        if pattern is None:
            return graph
        for spec in graph.inputs.values():
            if (
                spec.ref().for_plan_type(ArtifactOutputPlan) not in self.planner.declared
                and self.metadata_artifact_available(spec.name)
            ):
                value = self.planner.ctx.source_handler.resolve_metadata_artifact(
                    spec.name,
                    self.planner.ctx.dataset_root,
                )
                pattern = pattern.with_artifact_input_values({spec.name: value})
        return replace(graph, pattern=pattern)
