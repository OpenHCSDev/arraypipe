"""Relation and source-binding scope compilation for pipeline path planning."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Mapping

from arraypipe.artifacts.plans import (
    ArtifactInputPlan,
    ArtifactOutputPlan,
    ArtifactSpecRef,
)
from arraypipe.artifacts.specs import ArtifactSpec, ArtifactSpecCollection
from arraypipe.axes.axis_declarations import AxisFamily, GroupingDeclaration
from arraypipe.axes.component_group_scope import ComponentGroupScope
from arraypipe.axes.component_set import ComponentSet
from arraypipe.pipeline.artifact_declarations import MissingArtifactInputError
from arraypipe.pipeline.artifact_planning import ArtifactGraph
from arraypipe.pipeline.path_planner_execution_groups import (
    PathPlannerComponentScopes,
    PathPlannerMetadataArtifactInjection,
)
from arraypipe.source.source_binding_declarations import SourceBindingDeclarationsMixin


@dataclass(frozen=True)
class PathPlannerRelationScopesStage(PathPlannerMetadataArtifactInjection):
    """Compile source-binding domains and relation lineage scopes for artifact graphs."""

    def source_binding_component_domains(
        self,
        specs: Iterable[ArtifactSpec],
        source_bindings: SourceBindingDeclarationsMixin,
        available_artifacts: ArtifactSpecCollection,
    ) -> tuple[ComponentGroupScope, ...]:
        """Compile every declared component domain owned by source bindings."""

        bindings = source_bindings.bindings_for_artifact_specs(
            specs,
            available_artifacts,
        )
        binding_domains = tuple(
            binding.component_domains(
                realized_source_metadata=self.planner.session.realized_source_metadata
            )
            for binding in bindings
        )
        return tuple(
            ComponentGroupScope.of(values, component=component)
            for component in AxisFamily.active().axes
            for values in (
                tuple(dict.fromkeys(
                    value
                    for domains in binding_domains
                    for value in domains.get(component, ())
                )),
            )
            if values
        )

    def output_groups_from_declared_relations(
        self,
        declarations: ArtifactGraph,
        *,
        group_scope: ComponentGroupScope,
        relation_source_scopes: Mapping[ArtifactSpecRef, ComponentGroupScope],
        consumer_variable_components: ComponentSet,
        step_index: int,
        step_name: str | None,
    ) -> Mapping[ArtifactSpecRef, ComponentGroupScope]:
        """Return output groups after applying declared artifact relations."""
        output_groups: dict[ArtifactSpecRef, ComponentGroupScope] = {}
        for producer in declarations.producers:
            output_ref = producer.spec.ref()
            if producer.has_explicit_invocation_group_ownership():
                output_groups[output_ref] = ComponentGroupScope.of(
                    producer.groups,
                    component=group_scope.component,
                )
                continue
            lineage_refs = producer.spec.group_scope_sources()
            if not lineage_refs:
                output_groups[output_ref] = group_scope
                continue
            try:
                lineage_scopes = tuple(
                    relation_source_scopes[source] for source in lineage_refs
                )
            except KeyError as exc:
                source = exc.args[0]
                if not isinstance(source, ArtifactSpecRef):
                    raise
                raise MissingArtifactInputError(
                    step_id=step_index,
                    artifact_key=source.name,
                    step_name=step_name,
                ) from exc
            projected_scopes = tuple(
                lineage_scope.output_lineage_scope(
                    group_scope,
                    consumer_variable_components,
                )
                for lineage_scope in lineage_scopes
            )
            first_scope = projected_scopes[0]
            output_groups[output_ref] = (
                first_scope
                if all(scope == first_scope for scope in projected_scopes[1:])
                else group_scope
            )
        return output_groups

    @staticmethod
    def output_relation_source_scopes_by_ref(
        declarations: ArtifactGraph,
        relation_source_scopes: Mapping[
            ArtifactSpecRef,
            ComponentGroupScope,
        ],
    ) -> dict[ArtifactSpecRef, ComponentGroupScope]:
        """Project input-qualified lineage for outputs without changing storage scope."""

        resolved = dict(relation_source_scopes)

        def declared_scope(source_ref: ArtifactSpecRef) -> ComponentGroupScope:
            try:
                return relation_source_scopes[source_ref]
            except KeyError as exc:
                raise ValueError(
                    "Output lineage source has no compiled scope: " f"{source_ref!r}."
                ) from exc

        for source_ref, lineage_refs in declarations.input_lineage_order:
            if not lineage_refs:
                declared_scope(source_ref)
                continue
            lineage_scopes = tuple(
                declared_scope(source_ref) if ref == source_ref else resolved[ref]
                for ref in lineage_refs
            )
            projected = ComponentGroupScope.union_compatible(lineage_scopes)
            if projected is None:
                raise ValueError(
                    f"Input {source_ref!r} has incompatible group-lineage scopes "
                    f"{lineage_scopes!r}."
                )
            resolved[source_ref] = projected
        return resolved

    @staticmethod
    def output_group_scope_sources_by_group(
        spec: ArtifactSpec,
        group_scope: ComponentGroupScope,
        relation_source_scopes: Mapping[ArtifactSpecRef, ComponentGroupScope],
    ) -> dict[str | None, tuple[ArtifactSpecRef, ...]]:
        """Compile exact relation sources for each output component group."""

        source_refs = spec.group_scope_sources()
        if not source_refs:
            return {}
        sources_by_group: dict[str | None, tuple[ArtifactSpecRef, ...]] = {}
        for group_key in group_scope.keys:
            if group_key is None:
                selected = source_refs
            else:
                selected = tuple(
                    source_ref
                    for source_ref in source_refs
                    if relation_source_scopes[source_ref].may_supply_key(
                        group_scope.component, group_key
                    )
                )
            if not selected:
                raise ValueError(
                    f"Artifact output {spec.ref()!r} group {group_key!r} has no "
                    "declared group-scope source."
                )
            sources_by_group[group_key] = selected
        return sources_by_group

    def relation_source_scopes_by_ref(
        self,
        declarations: ArtifactGraph,
        artifact_inputs: Mapping[ArtifactSpecRef, ArtifactInputPlan],
        *,
        group_scope: ComponentGroupScope,
        source_bindings: SourceBindingDeclarationsMixin,
        group_by: type[GroupingDeclaration],
    ) -> dict[ArtifactSpecRef, ComponentGroupScope]:
        """Return exact group scopes for every declared relation source."""

        source_scopes_by_ref: dict[ArtifactSpecRef, ComponentGroupScope] = {}
        ArtifactInputPlan.require_exact_map(
            artifact_inputs,
            boundary="Path planner artifact input",
        )
        component = group_scope.component
        if component is None:
            grouped_component = PathPlannerComponentScopes.component_from_group_by(
                group_by
            )
            if grouped_component is not None:
                component = AxisFamily.active().require(grouped_component)
        for input_ref, spec in declarations.inputs.items():
            input_plan = artifact_inputs.get(input_ref)
            if input_plan is None:
                context_producer = (
                    self.planner.artifact_context.available_artifact_producer_for(spec)
                )
                if context_producer is not None:
                    source_scopes_by_ref[spec.ref()] = (
                        self.planner.execution_groups.context_producer_scope(
                            context_producer,
                            source_component=component,
                        )
                    )
                continue
            source_scopes_by_ref[spec.ref()] = (
                input_plan.group_scope
                if component is None
                else input_plan.relation_scope(component)
            )
        for binding in source_bindings.binding_declarations:
            identity_values = (
                binding.component_values(
                    component,
                    realized_source_metadata=(
                        self.planner.session.realized_source_metadata
                    ),
                )
                if component is not None
                else ()
            )
            binding_scope = (
                ComponentGroupScope.of(
                    identity_values,
                    component=component,
                )
                if identity_values
                else group_scope
            )
            source_scopes_by_ref.setdefault(
                binding.input_spec().ref(),
                binding_scope,
            )
        relation_sources = tuple(
            dict.fromkeys(
                source_ref
                for spec in (
                    *declarations.inputs.values(),
                    *declarations.outputs.values(),
                )
                for source_ref in spec.dependency_refs()
            )
        )
        for source_ref in relation_sources:
            if source_ref in source_scopes_by_ref:
                continue
            producer_plan = self.planner.declared.get(
                source_ref.for_plan_type(ArtifactOutputPlan)
            )
            if producer_plan is None:
                continue
            source_scopes_by_ref[source_ref] = (
                producer_plan.group_scope
                if component is None
                else producer_plan.relation_scope(component)
            )
        for spec in dict.fromkeys(
            consumer.spec for consumer in declarations.consumers
        ):
            active_spec = self.planner.artifact_context.available_artifacts.by_name_and_artifact_type(
                spec.name, spec.artifact_type
            )
            lineage_spec = spec if active_spec is None else active_spec
            source_stack_scopes = tuple(
                source_scopes_by_ref[source_ref]
                for source_ref in lineage_spec.source_stack_scope_sources()
                if source_ref in source_scopes_by_ref
                and source_scopes_by_ref[source_ref].component is group_scope.component
            )
            inherited_scope = ComponentGroupScope.union_compatible(
                source_stack_scopes
            )
            if inherited_scope is not None:
                source_scopes_by_ref[spec.ref()] = inherited_scope
        return source_scopes_by_ref
