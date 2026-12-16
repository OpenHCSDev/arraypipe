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
from arraypipe.array_pipeline.path_planner_execution_groups import (
    ArtifactPlanMaps,
    PathPlannerExecutionGroups,
)
from arraypipe.dataset_sources.source_binding_plans import (
    CompiledSourceBindingPlan,
    CompiledSourceUniversePlan,
)
from arraypipe.steps.abstract import AbstractStep
from arraypipe.artifacts.plans import ArtifactInputPlan
from arraypipe.array_pipeline.artifact_planning import ArtifactOutputMaterializationPlanner
from arraypipe.artifacts.specs import ArtifactSpec
from arraypipe.artifacts.plans import ArtifactSpecRef
from arraypipe.axes.axis_declarations import Axis
from typing import Mapping
from arraypipe.array_pipeline.artifact_declarations import MissingArtifactInputError
from typing import Optional
from arraypipe.array_pipeline.path_planner_relation_scopes import PathPlannerRelationScopesStage
from arraypipe.array_pipeline.path_planner_execution_groups import PathPlannerStepDisplayName
from arraypipe.dataset_sources.source_binding_declarations import SourceBindingDeclarationsMixin
from arraypipe.axes.component_group_scope import UngroupedScope
from arraypipe.array_pipeline.path_planner_artifact_io import _ProducerArtifactInputPlan
from collections import defaultdict
from arraypipe.artifacts.input_projection import ArtifactInputProjectionPlan
from arraypipe.artifacts.specs import ArtifactSpecCollection
from collections.abc import Callable
from arraypipe.array_callable.compiled_function_group import CompiledFunctionGroup
from arraypipe.array_callable.function_patterns import CompiledFunctionInvocation
from arraypipe.array_callable.compiled_function_pattern import CompiledFunctionPattern
from arraypipe.array_callable.function_patterns import InvocationArtifactInputEdgePlan
from arraypipe.array_callable.function_pattern_syntax import InvocationArtifactInputProjectionKey
from arraypipe.array_callable.function_patterns import MainFlowInputProjection
from arraypipe.array_callable.function_patterns import RuntimeParameterBinding
from collections.abc import Sequence
from arraypipe.axes.component_group_scope import SingleKeyScope
from arraypipe.array_callable.compiled_function_pattern import compile_function_pattern
from objectstate import get_base_type_for_lazy
from dataclasses import replace


@dataclass(frozen=True)
class PathPlannerArtifactStage(PathPlannerRelationScopesStage):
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

    def process_artifact_outputs(
        self,
        declarations: ArtifactGraph,
        sid: int,
        output_groups: Mapping[ArtifactSpecRef, ComponentGroupScope] | None = None,
        *,
        execution_scope: FunctionStepExecutionScope,
        artifact_inputs: Mapping[ArtifactSpecRef, ArtifactInputPlan],
        relation_source_scopes: (
            Mapping[
                ArtifactSpecRef,
                ComponentGroupScope,
            ]
            | None
        ) = None,
        source_bindings: SourceBindingDeclarationsMixin,
        variable_components: ComponentSet,
        step_name: Optional[str] = None,
    ) -> dict[ArtifactSpecRef, ArtifactOutputPlan]:
        """Compile storage plans for artifacts produced by this step."""
        result: dict[ArtifactSpecRef, ArtifactOutputPlan] = {}
        outputs = declarations.outputs
        ArtifactInputPlan.require_exact_map(
            artifact_inputs,
            boundary="Path planner artifact input",
        )
        if output_groups is not None:
            for output_ref, output_scope in output_groups.items():
                if not isinstance(output_ref, ArtifactSpecRef):
                    raise TypeError(
                        "Path planner output-group maps require ArtifactSpecRef "
                        f"keys, got {type(output_ref).__name__}."
                    )
                if not isinstance(output_scope, ComponentGroupScope):
                    raise TypeError(
                        "Path planner output-group maps require "
                        "ComponentGroupScope values, got "
                        f"{type(output_scope).__name__} for {output_ref!r}."
                    )
                if output_ref not in outputs:
                    raise ValueError(
                        f"Path planner output-group key {output_ref!r} is not an "
                        "exact declared output."
                    )
        if not outputs:
            return result

        relation_source_scopes = relation_source_scopes or {}
        available_artifacts = self.planner.artifact_context.available_artifacts
        main_flow_artifacts = self.planner.artifact_context.main_flow_artifacts

        for output_ref, spec in sorted(
            outputs.items(),
            key=lambda item: item[1].name,
        ):
            key = spec.name
            path = self.planner.paths.artifact_path(
                declarations.require_output_storage_key(output_ref),
                sid,
                execution_scope=execution_scope,
            )
            group_scope = (
                output_groups[output_ref]
                if output_groups is not None and output_ref in output_groups
                else UngroupedScope()
            )
            paths_by_group = self.planner.paths.paths_by_group(str(path), group_scope)
            source_stack_axes: list[ComponentSet] = []
            source_stack_domains: list[ComponentGroupScope] = []
            source_binding_domains: list[ComponentGroupScope] = []
            for source_ref in spec.source_stack_scope_sources():
                source_plan = artifact_inputs.get(source_ref)
                relation_scope = relation_source_scopes.get(source_ref)
                if relation_scope is not None:
                    source_stack_domains.extend(relation_scope.as_grouped())
                if source_plan is not None:
                    source_stack_domains.extend(
                        domain
                        for domain in source_plan.component_domains
                    )
                    source_stack_axes.append(
                        source_plan.runtime_variable_components(variable_components)
                    )
                    continue

                source_binding = source_bindings.binding_for_artifact_ref(source_ref)
                main_flow_spec = main_flow_artifacts.by_ref(source_ref)
                source_spec = (
                    source_binding.input_spec()
                    if source_binding is not None
                    else main_flow_spec
                )
                if source_spec is not None:
                    source_binding_domains.extend(
                        self.source_binding_component_domains(
                            (source_spec,),
                            source_bindings,
                            available_artifacts,
                        )
                    )

                if source_spec is None:
                    raise ValueError(
                        f"Artifact output {spec.ref()!r} preserves the stack of "
                        f"undeclared input {source_ref!r}."
                    )
                source_binding_axes = (
                    source_bindings.runtime_variable_components_for_artifact_specs(
                        (source_spec,),
                        available_artifacts,
                        variable_components,
                    )
                )
                if source_binding_axes is not None:
                    source_stack_axes.append(source_binding_axes)
                    continue
                if main_flow_spec is not None:
                    source_stack_axes.append(variable_components)
                    continue
                raise ValueError(
                    f"Artifact output {spec.ref()!r} preserves the stack of "
                    f"undeclared input {source_ref!r}."
                )
            lineage_domains_by_component: dict[
                type[Axis],
                list[ComponentGroupScope],
            ] = defaultdict(list)
            for grouped in (
                grouped
                for domain in source_stack_domains
                for grouped in domain.as_grouped()
            ):
                if grouped not in lineage_domains_by_component[grouped.component]:
                    lineage_domains_by_component[grouped.component].append(grouped)
            binding_domains_by_component: dict[
                type[Axis],
                list[ComponentGroupScope],
            ] = defaultdict(list)
            for grouped in (
                grouped
                for domain in source_binding_domains
                for grouped in domain.as_grouped()
            ):
                if grouped not in binding_domains_by_component[grouped.component]:
                    binding_domains_by_component[grouped.component].append(grouped)
            component_domains_list: list[ComponentGroupScope] = []
            components = ComponentSet.collect(
                lineage_domains_by_component,
                binding_domains_by_component,
            )
            for component in components:
                lineage_domain = ComponentGroupScope.union_compatible(
                    lineage_domains_by_component[component]
                )
                binding_domain = ComponentGroupScope.union_compatible(
                    binding_domains_by_component[component]
                )
                if lineage_domain is None:
                    if binding_domain is None:
                        raise RuntimeError(
                            "Artifact output component-domain compilation lost its scope."
                        )
                    component_domains_list.append(binding_domain)
                    continue
                if binding_domain is not None and not lineage_domain.selectable_from(
                    binding_domain
                ):
                    raise ValueError(
                        f"Artifact output {spec.ref()!r} inherits "
                        f"{component.name!r} lineage {lineage_domain!r} outside "
                        f"source-binding domain {binding_domain!r}."
                    )
                component_domains_list.append(lineage_domain)
            component_domains = tuple(component_domains_list)
            if source_stack_axes and any(
                axes != source_stack_axes[0] for axes in source_stack_axes[1:]
            ):
                raise ValueError(
                    f"Artifact output {spec.ref()!r} declares incompatible "
                    "source-stack axes: "
                    f"{tuple(axes.as_tuple() for axes in source_stack_axes)!r}."
                )
            result[output_ref] = ArtifactOutputPlan(
                name=key,
                path=str(path),
                artifact_type=spec.artifact_type,
                materialization=(
                    ArtifactOutputMaterializationPlanner.materialization_for(
                        spec,
                        self.planner.future_artifact_inputs[sid],
                    )
                ),
                viewer_streaming=spec.viewer_streaming,
                sidecar_role=spec.sidecar_role,
                relations=spec.relations,
                group_scope_sources_by_group=(
                    self.output_group_scope_sources_by_group(
                        spec,
                        group_scope,
                        relation_source_scopes,
                    )
                ),
                group_scope=group_scope,
                variable_components=(
                    source_stack_axes[0].as_tuple() if source_stack_axes else ()
                ),
                component_domains=component_domains,
                paths_by_group=paths_by_group,
                producer_step_index=sid,
                producer_step_scope_id=self.planner.plans[sid].step_scope_id,
                producer_step_name=step_name,
            )
            self.planner.declared[output_ref] = result[output_ref]

        return result

    def process_artifact_inputs(
        self,
        declarations: ArtifactGraph,
        sid: int,
        consumer_scope: ComponentGroupScope,
        source_bindings: SourceBindingDeclarationsMixin,
        variable_components: ComponentSet,
        step_name: Optional[str] = None,
        *,
        execution_scope: FunctionStepExecutionScope,
    ) -> dict[ArtifactSpecRef, ArtifactInputPlan]:
        """Compile storage plans for artifacts consumed by this step."""
        result: dict[ArtifactSpecRef, ArtifactInputPlan] = {}
        if not declarations.consumers:
            return result

        step_outputs = declarations.outputs
        consumers = sorted(
            declarations.consumers,
            key=lambda consumer: consumer.spec.name,
        )
        for consumer in consumers:
            input_spec = consumer.spec
            input_ref = input_spec.ref()
            key = input_spec.name
            producer_ref = input_ref.for_plan_type(ArtifactOutputPlan)
            if producer_ref in self.planner.declared:
                result[input_ref] = self._producer_artifact_input_plan(
                    producer_ref,
                    input_spec,
                    sid,
                    step_name,
                )
            elif producer_ref in step_outputs:
                output_spec = step_outputs[producer_ref]
                if output_spec.sidecar_role is not input_spec.sidecar_role:
                    raise ValueError(
                        f"Artifact '{key}' is produced with sidecar role "
                        f"{output_spec.sidecar_role!r} but consumed with "
                        f"{input_spec.sidecar_role!r} in step '{step_name or sid}'."
                    )
                result[input_ref] = self._build_artifact_input_plan(
                    input_spec=input_spec,
                    path=str(
                        self.planner.paths.artifact_path(
                            declarations.require_output_storage_key(producer_ref),
                            sid,
                            execution_scope=execution_scope,
                        )
                    ),
                    artifact_type=input_spec.artifact_type,
                    relations=output_spec.relations,
                    group_scope=consumer_scope,
                    variable_components=variable_components.as_tuple(),
                    source_step_id=sid,
                    source_step_scope_id=self.planner.plans[sid].step_scope_id,
                )
            elif self.planner.has_bound_or_main_flow_source(
                input_ref,
                source_bindings,
            ):
                continue
            elif not self.planner.can_resolve_metadata_artifact(key):
                raise MissingArtifactInputError(
                    step_id=sid,
                    artifact_key=key,
                    step_name=step_name,
                )

        return result

    def _producer_artifact_input_plan(
        self,
        producer_ref: ArtifactSpecRef,
        input_spec: ArtifactSpec,
        sid: int,
        step_name: Optional[str],
    ) -> ArtifactInputPlan:
        producer = self.planner.declared[producer_ref]
        bound_producer = _ProducerArtifactInputPlan(producer)
        key = input_spec.name
        if producer.artifact_type != input_spec.artifact_type:
            producer_name = bound_producer.display_name
            consumer_name = self._consumer_step_display_name(step_name, sid)
            raise ValueError(
                f"Artifact input '{key}' in step '{consumer_name}' expects "
                f"{input_spec.artifact_type.value}, but producer step '{producer_name}' "
                f"provides {producer.artifact_type.value}."
            )
        if producer.sidecar_role is not input_spec.sidecar_role:
            producer_name = bound_producer.display_name
            consumer_name = self._consumer_step_display_name(step_name, sid)
            raise ValueError(
                f"Artifact input '{key}' in step '{consumer_name}' expects "
                f"sidecar role {input_spec.sidecar_role!r}, but producer step "
                f"'{producer_name}' provides {producer.sidecar_role!r}."
            )
        producer_scope = producer.group_scope
        producer_paths_by_group = bound_producer.paths_by_group()

        return self._build_artifact_input_plan(
            input_spec=input_spec,
            path=bound_producer.input_path(
                producer_scope,
                producer_paths_by_group,
            ),
            artifact_type=producer.artifact_type,
            relations=producer.relations,
            paths_by_group=producer_paths_by_group,
            group_scope=producer_scope,
            variable_components=producer.variable_components,
            component_domains=producer.component_domains,
            source_step_id=producer.producer_step_index,
            source_step_scope_id=producer.producer_step_scope_id,
        )

    @staticmethod
    def _build_artifact_input_plan(
        *,
        input_spec: ArtifactSpec,
        path: str,
        artifact_type,
        relations,
        group_scope: ComponentGroupScope,
        variable_components,
        source_step_id: int | str | None,
        source_step_scope_id: str | None,
        paths_by_group: dict[Optional[str], str] | None = None,
        component_domains: tuple[ComponentGroupScope, ...] = (),
    ) -> ArtifactInputPlan:
        return ArtifactInputPlan(
            name=input_spec.name,
            path=path,
            artifact_type=artifact_type,
            sidecar_role=input_spec.sidecar_role,
            relations=relations,
            paths_by_group=paths_by_group,
            group_scope=group_scope,
            variable_components=variable_components,
            component_domains=component_domains,
            source_step_id=source_step_id,
            source_step_scope_id=source_step_scope_id,
        )

    @staticmethod
    def _consumer_step_display_name(
        step_name: str | None,
        sid: int,
    ) -> PathPlannerStepDisplayName:
        return sid if step_name is None else step_name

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
