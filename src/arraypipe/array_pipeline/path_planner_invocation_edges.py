"""Compiled function-pattern and invocation input-edge planning stage."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from typing import Mapping

from objectstate import get_base_type_for_lazy

from arraypipe.artifacts.input_projection import ArtifactInputProjectionPlan
from arraypipe.artifacts.plans import (
    ArtifactInputPlan,
    ArtifactOutputPlan,
    ArtifactSpecRef,
)
from arraypipe.artifacts.specs import ArtifactSpec, ArtifactSpecCollection
from arraypipe.axes.axis_declarations import Axis
from arraypipe.axes.component_group_scope import (
    ComponentGroupScope,
    SingleKeyScope,
)
from arraypipe.axes.component_set import ComponentSet
from arraypipe.array_callable.compiled_function_group import CompiledFunctionGroup
from arraypipe.array_callable.compiled_function_pattern import (
    CompiledFunctionPattern,
    compile_function_pattern,
)
from arraypipe.array_callable.function_pattern_syntax import InvocationArtifactInputProjectionKey
from arraypipe.array_callable.function_patterns import (
    CompiledFunctionInvocation,
    InvocationArtifactInputEdgePlan,
    MainFlowInputProjection,
    RuntimeParameterBinding,
)
from arraypipe.dataset_sources.source_bindings_config import (
    EMPTY_SOURCE_BINDINGS,
    StepSourceBindingsConfig,
)
from arraypipe.array_pipeline.artifact_planning import ArtifactGraph
from arraypipe.array_pipeline.path_planner_relation_scopes import (
    PathPlannerRelationScopesStage,
)
from arraypipe.dataset_sources.source_binding_declarations import SourceBindingDeclarationsMixin
from arraypipe.dataset_sources.source_binding_plans import CompiledSourceBindingPlan
from arraypipe.steps.abstract import AbstractStep


@dataclass(frozen=True)
class PathPlannerInvocationEdgesStage(PathPlannerRelationScopesStage):
    """Compile executable function-pattern graphs and invocation input edges."""

    def build_step_compiled_function_pattern(
        self,
        step: AbstractStep,
        step_index: int,
        artifact_inputs: Mapping[ArtifactSpecRef, ArtifactInputPlan],
        artifact_outputs: Mapping[ArtifactSpecRef, ArtifactOutputPlan],
        relation_source_scopes: Mapping[
            ArtifactSpecRef,
            ComponentGroupScope,
        ],
        execution_group_scope: ComponentGroupScope,
        declarations: ArtifactGraph,
    ) -> CompiledFunctionPattern:
        """Build the executable function-pattern graph for a FunctionStep."""
        step_context = self.planner.artifact_context
        step_values = vars(step)
        pipeline_values = vars(self.planner.session.global_config)
        runtime_parameter_bindings: list[RuntimeParameterBinding] = []
        for parameter in declarations.config_parameters_for_step(step.name):
            parameter_name = parameter.name
            provider = (
                step_values[parameter_name]
                if parameter_name in step_values
                else pipeline_values[parameter_name]
            )
            parameter_type = (
                get_base_type_for_lazy(parameter.annotation) or parameter.annotation
            )
            if not isinstance(provider, parameter_type):
                raise TypeError(
                    f"FunctionStep {step.name!r} config parameter "
                    f"{parameter_name!r} requires {parameter_type.__name__}, got "
                    f"{type(provider).__name__}."
                )
            runtime_parameter_bindings.append(
                RuntimeParameterBinding(
                    parameter_name=parameter_name,
                    value=provider,
                )
            )

        compiled_pattern = compile_function_pattern(
            declarations,
            artifact_inputs,
            artifact_outputs,
            runtime_parameter_bindings=tuple(runtime_parameter_bindings),
            path_resolver=self.planner.session.path_resolver,
        )
        available_artifacts = step_context.available_artifacts.rebind(
            compiled_pattern.coalesced_artifact_output_specs()
        )
        return self.compile_invocation_input_edges(
            compiled_pattern,
            artifact_inputs=artifact_inputs,
            relation_source_scopes=relation_source_scopes,
            execution_group_scope=execution_group_scope,
            consumer_variable_components=ComponentSet.of(
                step.processing_config.variable_components or ()
            ),
            source_bindings=step_context.source_bindings,
            available_artifacts=available_artifacts,
            main_flow_artifacts=step_context.main_flow_artifacts,
            metadata_artifact_available=self.metadata_artifact_available,
        )

    def compile_invocation_input_edges(
        self,
        compiled_pattern: CompiledFunctionPattern,
        *,
        artifact_inputs: Mapping[ArtifactSpecRef, ArtifactInputPlan],
        relation_source_scopes: Mapping[
            ArtifactSpecRef,
            ComponentGroupScope,
        ],
        execution_group_scope: ComponentGroupScope,
        consumer_variable_components: ComponentSet,
        source_bindings: StepSourceBindingsConfig | CompiledSourceBindingPlan = EMPTY_SOURCE_BINDINGS,
        available_artifacts: ArtifactSpecCollection = ArtifactSpecCollection(()),
        main_flow_artifacts: ArtifactSpecCollection = ArtifactSpecCollection(()),
        metadata_artifact_available: Callable[[str], bool] = lambda _name: False,
    ) -> CompiledFunctionPattern:
        """Compile exact invocation-to-input projections from nominal contracts."""

        groups: list[CompiledFunctionGroup] = []
        for group in compiled_pattern.groups:
            invocations: list[CompiledFunctionInvocation] = []
            for invocation in group.invocations:
                invocation_scope: ComponentGroupScope
                if compiled_pattern.is_grouped:
                    grouped_scope = execution_group_scope.require_grouped(
                        f"Grouped invocation {invocation.key!r} execution"
                    )
                    invocation_scope = SingleKeyScope(
                        grouped_scope.component,
                        grouped_scope.resolve_runtime_key(invocation.key.group_key),
                    )
                else:
                    invocation_scope = execution_group_scope.shared_invocation_scope()
                selected_plans = invocation.contract.select_plans(
                    ArtifactInputPlan,
                    artifact_inputs,
                )
                input_edge_keys = InvocationArtifactInputProjectionKey.for_input_count(
                    invocation.key,
                    len(invocation.contract.artifact_inputs),
                )
                selected_plans_by_ref = {plan.ref(): plan for plan in selected_plans}
                adapter = invocation.contract.runtime_adapter
                owns_artifact_inputs = (
                    adapter is not None and adapter.manages_artifact_inputs
                )
                raw_main_flow_refs = (
                    main_flow_artifacts.ref_set()
                    .intersection(invocation.contract.output_group_scope_sources)
                    if not owns_artifact_inputs
                    else frozenset()
                )
                edges: list[InvocationArtifactInputEdgePlan] = []
                for input_edge_key, input_spec in zip(
                    input_edge_keys,
                    invocation.contract.artifact_inputs,
                    strict=True,
                ):
                    storage_plan = (
                        None if input_spec.ref() in raw_main_flow_refs
                        else selected_plans_by_ref.get(input_spec.ref())
                    )
                    if storage_plan is None:
                        edges.append(
                            InvocationArtifactInputEdgePlan.from_source_declarations(
                                key=input_edge_key,
                                spec=input_spec,
                                main_flow_artifacts=main_flow_artifacts,
                                invocation_sources=invocation.contract.group_scope_inputs,
                                metadata_available=metadata_artifact_available(input_spec.name),
                                source_binding_available=source_bindings.declares_artifact_ref(input_spec.ref()),
                            )
                        )
                        continue
                    edges.append(
                        self.invocation_input_edge(
                            invocation,
                            input_edge_key,
                            input_spec=input_spec,
                            storage_plan=storage_plan,
                            invocation_scope=invocation_scope,
                            relation_source_scopes=relation_source_scopes,
                            consumer_variable_components=consumer_variable_components,
                            source_bindings=source_bindings,
                            available_artifacts=available_artifacts,
                            main_flow_projection=InvocationArtifactInputEdgePlan.source_projection(
                                input_spec,
                                main_flow_artifacts,
                                invocation.contract.group_scope_inputs,
                            ) if owns_artifact_inputs else None,
                        )
                    )
                invocations.append(invocation.with_artifact_input_edges(tuple(edges)))
            groups.append(replace(group, invocations=tuple(invocations)))
        return replace(compiled_pattern, groups=tuple(groups))

    def invocation_input_edge(
        self,
        invocation: CompiledFunctionInvocation,
        input_edge_key: InvocationArtifactInputProjectionKey,
        *,
        input_spec: ArtifactSpec,
        storage_plan: ArtifactInputPlan,
        invocation_scope: ComponentGroupScope,
        relation_source_scopes: Mapping[
            ArtifactSpecRef,
            ComponentGroupScope,
        ],
        consumer_variable_components: ComponentSet,
        source_bindings: SourceBindingDeclarationsMixin,
        available_artifacts: ArtifactSpecCollection,
        main_flow_projection: MainFlowInputProjection | None,
    ) -> InvocationArtifactInputEdgePlan:
        """Compile one exact relation-owned invocation input edge."""

        if input_edge_key.invocation_key != invocation.key:
            raise ValueError(
                f"Invocation {invocation.key!r} cannot compile input edge for "
                f"{input_edge_key.invocation_key!r}."
            )
        artifact_ref = storage_plan.ref()
        if input_spec.ref() != artifact_ref:
            raise ValueError(
                f"Invocation {invocation.key!r} input declaration "
                f"{input_spec.ref()!r} does not match compiled plan {artifact_ref!r}."
            )
        if invocation.contract.execution_scope.spans_dataset:
            projection = ArtifactInputProjectionPlan(
                invocation_scope=invocation_scope,
                producer_selection_scope=storage_plan.group_scope,
            )
        else:
            relation_scopes = tuple(
                self.require_relation_source_scope(
                    source_ref,
                    relation_source_scopes,
                    invocation,
                )
                for source_ref in input_spec.group_scope_sources()
            )
            source_binding_domains = (
                storage_plan.for_storage_plan_invocation_input_edge(source_bindings, available_artifacts, self, input_spec)
            )
            storage_domains = tuple(
                domain
                for domain in storage_plan.component_domains
            )
            component_scopes = self.exact_component_scopes(
                storage_domains,
                relation_scopes,
                component_domains=(
                    *storage_domains,
                    *source_binding_domains,
                ),
                invocation_scope=invocation_scope,
                invocation=invocation,
                artifact_ref=artifact_ref,
            )
            producer_selection_scope = ArtifactInputProjectionPlan.producer_selection_for_invocation(
                input_spec=input_spec,
                storage_plan=storage_plan,
                component_scopes=component_scopes,
                consumer_variable_components=consumer_variable_components,
                invocation_key=invocation.key,
                execution_scope=invocation.contract.execution_scope,
            )

            projection = ArtifactInputProjectionPlan(
                invocation_scope=invocation_scope,
                producer_selection_scope=producer_selection_scope,
                component_scopes=component_scopes,
                consumer_variable_components=consumer_variable_components.as_tuple(),
            )
        return InvocationArtifactInputEdgePlan.from_compiled_projection(
            key=input_edge_key,
            spec=input_spec,
            storage_plan=storage_plan,
            projection=projection,
            main_flow_projection=main_flow_projection,
        )

    @staticmethod
    def require_relation_source_scope(
        source_ref: ArtifactSpecRef,
        relation_source_scopes: Mapping[
            ArtifactSpecRef,
            ComponentGroupScope,
        ],
        invocation: CompiledFunctionInvocation,
    ) -> ComponentGroupScope:
        """Return one exact compiler-resolved relation source scope."""

        try:
            return relation_source_scopes[source_ref]
        except KeyError as exc:
            raise ValueError(
                f"Invocation {invocation.key!r} relation source {source_ref!r} "
                "has no compiled scope."
            ) from exc

    @staticmethod
    def exact_component_scopes(
        storage_domains: Sequence[ComponentGroupScope],
        relation_scopes: Sequence[ComponentGroupScope],
        *,
        component_domains: Sequence[ComponentGroupScope],
        invocation_scope: ComponentGroupScope,
        invocation: CompiledFunctionInvocation,
        artifact_ref: ArtifactSpecRef,
    ) -> tuple[ComponentGroupScope, ...]:
        """Resolve exact producer coordinates without conflating consumer scope."""

        by_component: dict[type[Axis], ComponentGroupScope] = {}
        storage_components: set[type[Axis]] = set()
        for grouped in (
            grouped for domain in storage_domains for grouped in domain.as_grouped()
        ):
            if grouped.single_key() is None:
                continue
            by_component[grouped.component] = grouped
            storage_components.add(grouped.component)

        for scope in (
            grouped for scope in relation_scopes for grouped in scope.as_grouped()
        ):
            component = scope.component
            existing = by_component.get(component)
            if component in storage_components:
                continue
            if existing is not None and existing != scope:
                raise ValueError(
                    f"Invocation {invocation.key!r} input {artifact_ref!r} declares "
                    f"conflicting {component.name!r} coordinates {existing!r} and "
                    f"{scope!r}."
                )
            by_component[component] = scope

        for domain in (
            grouped for domain in component_domains for grouped in domain.as_grouped()
        ):
            component = domain.component
            exact_scope = by_component.get(component)
            if exact_scope is not None and not exact_scope.selectable_from(domain):
                raise ValueError(
                    f"Invocation {invocation.key!r} input {artifact_ref!r} "
                    f"has exact {component.name!r} coordinate {exact_scope!r} "
                    f"outside component domain {domain!r}."
                )

        for grouped in invocation_scope.as_grouped():
            by_component.setdefault(grouped.component, grouped)
        return tuple(by_component.values())
