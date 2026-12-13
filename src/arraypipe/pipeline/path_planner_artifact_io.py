"""Artifact input and output storage-plan compilation stage."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Mapping, Optional

from arraypipe.artifacts.plans import (
    ArtifactInputPlan,
    ArtifactOutputPlan,
    ArtifactSpecRef,
)
from arraypipe.artifacts.specs import ArtifactSpec
from arraypipe.axes.axis_declarations import Axis
from arraypipe.axes.component_group_scope import (
    ComponentGroupScope,
    UngroupedScope,
)
from arraypipe.axes.component_set import ComponentSet
from arraypipe.callable.callable_declarations import FunctionStepExecutionScope
from arraypipe.pipeline.artifact_declarations import MissingArtifactInputError
from arraypipe.pipeline.artifact_planning import (
    ArtifactGraph,
    ArtifactOutputMaterializationPlanner,
)
from arraypipe.pipeline.path_planner_execution_groups import (
    PathPlannerStepDisplayName,
)
from arraypipe.pipeline.path_planner_relation_scopes import (
    PathPlannerRelationScopesStage,
)
from arraypipe.source.source_binding_declarations import SourceBindingDeclarationsMixin


@dataclass(frozen=True)
class PathPlannerArtifactIoStage(PathPlannerRelationScopesStage):
    """Compile per-step artifact output and input storage plans."""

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
            elif (
                source_bindings.binding_for_artifact_ref(input_spec.ref()) is not None
                or self.planner.artifact_context.main_flow_artifacts.by_ref(input_ref)
                is not None
            ):
                continue
            elif not self.planner.ctx.source_handler.can_resolve_metadata_artifact(
                key
            ):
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
        key = input_spec.name
        if producer.artifact_type != input_spec.artifact_type:
            producer_name = self._producer_artifact_display_name(producer)
            consumer_name = self._consumer_step_display_name(step_name, sid)
            raise ValueError(
                f"Artifact input '{key}' in step '{consumer_name}' expects "
                f"{input_spec.artifact_type.value}, but producer step '{producer_name}' "
                f"provides {producer.artifact_type.value}."
            )
        if producer.sidecar_role is not input_spec.sidecar_role:
            producer_name = self._producer_artifact_display_name(producer)
            consumer_name = self._consumer_step_display_name(step_name, sid)
            raise ValueError(
                f"Artifact input '{key}' in step '{consumer_name}' expects "
                f"sidecar role {input_spec.sidecar_role!r}, but producer step "
                f"'{producer_name}' provides {producer.sidecar_role!r}."
            )
        producer_scope = producer.group_scope
        producer_paths_by_group = self._producer_artifact_paths_by_group(producer)

        return self._build_artifact_input_plan(
            input_spec=input_spec,
            path=self._producer_artifact_input_path(
                producer,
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
    def _producer_artifact_display_name(
        producer: ArtifactOutputPlan,
    ) -> PathPlannerStepDisplayName:
        if producer.producer_step_name is not None:
            return producer.producer_step_name
        if producer.producer_step_index is not None:
            return producer.producer_step_index
        return "unknown"

    @staticmethod
    def _consumer_step_display_name(
        step_name: str | None,
        sid: int,
    ) -> PathPlannerStepDisplayName:
        return sid if step_name is None else step_name

    @staticmethod
    def _producer_artifact_paths_by_group(
        producer: ArtifactOutputPlan,
    ) -> dict[Optional[str], str]:
        if producer.paths_by_group is None:
            return {}
        return dict(producer.paths_by_group)

    @staticmethod
    def _producer_artifact_input_path(
        producer: ArtifactOutputPlan,
        producer_scope: ComponentGroupScope,
        paths_by_group: Mapping[str | None, str],
    ) -> str:
        producer_group = producer_scope.single_key()
        if producer_group is not None:
            return paths_by_group.get(producer_group, producer.path)
        return producer.path
