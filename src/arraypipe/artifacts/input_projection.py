"""How one invocation selects from a producer's stored artifact input."""

from __future__ import annotations

from dataclasses import dataclass

from arraypipe.axes.axis_declarations import Axis
from arraypipe.axes.component_group_scope import ComponentGroupScope, GroupedScope
from arraypipe.axes.component_set import ComponentSet
from arraypipe.callable.callable_declarations import FunctionStepExecutionScope



@dataclass(frozen=True)
class ArtifactInputProjectionPlan:
    """Invocation-edge projection of one exact producer-owned artifact input."""

    invocation_scope: ComponentGroupScope
    producer_selection_scope: ComponentGroupScope
    component_scopes: tuple[ComponentGroupScope, ...] = ()
    consumer_variable_components: tuple[type[Axis], ...] = ()

    @staticmethod
    def declared_producer_selection_scope(
        input_spec: ArtifactSpec, storage_plan: ArtifactInputPlan
    ) -> ComponentGroupScope | None:
        """Resolve one producer selection declared by the input's relations."""

        producer_scope = storage_plan.group_scope
        scopes = input_spec.relation_answers(
            lambda relation: relation.input_producer_selection_scope(producer_scope)
        )
        if len(scopes) > 1:
            raise ValueError(
                f"Artifact input {input_spec.ref()!r} declares conflicting producer "
                f"selection scopes: {scopes!r}."
            )
        return scopes[0] if scopes else None

    @classmethod
    def producer_selection_for_invocation(
        cls,
        *,
        input_spec: ArtifactSpec,
        storage_plan: ArtifactInputPlan,
        component_scopes: tuple[ComponentGroupScope, ...],
        consumer_variable_components: ComponentSet,
        invocation_key: FunctionInvocationKey,
        execution_scope: FunctionStepExecutionScope,
    ) -> ComponentGroupScope:
        """Keep declaration-owned consumption separate from invocation dispatch."""


        declared = cls.declared_producer_selection_scope(input_spec, storage_plan)
        if declared is not None:
            return declared
        producer_scope = storage_plan.group_scope
        for grouped in producer_scope.as_grouped():
            if cls._retains_grouped_producer_scope(
                grouped,
                execution_scope=execution_scope,
                consumer_variable_components=consumer_variable_components,
            ):
                return grouped
            for scope in component_scopes:
                if scope.component is grouped.component:
                    return scope
            raise ValueError(
                f"Invocation {invocation_key!r} input {storage_plan.ref()!r} has "
                f"producer scope {grouped!r} but no exact relation-owned "
                "selection coordinate."
            )
        return producer_scope

    @staticmethod
    def _retains_grouped_producer_scope(
        grouped: GroupedScope,
        *,
        execution_scope: FunctionStepExecutionScope,
        consumer_variable_components: ComponentSet,
    ) -> bool:
        if execution_scope.spans_dataset:
            return True
        if grouped.single_key() is not None:
            return True
        return grouped.component in consumer_variable_components

    def __post_init__(self) -> None:
        for scope in (self.invocation_scope, self.producer_selection_scope):
            if not isinstance(scope, ComponentGroupScope):
                raise TypeError(
                    "Artifact input projection scopes must be ComponentGroupScope, "
                    f"got {type(scope).__name__}."
                )
        object.__setattr__(
            self,
            "component_scopes",
            ComponentGroupScope.one_per_component(
                self.component_scopes,
                owner="Artifact input projection",
            ),
        )
        object.__setattr__(
            self,
            "consumer_variable_components",
            ComponentSet.of(self.consumer_variable_components).as_tuple(),
        )

    def component_scope(
        self,
        component: type[Axis],
    ) -> ComponentGroupScope | None:
        """Return the exact compiled coordinate for one projected component."""

        return next(
            (scope for scope in self.component_scopes if scope.component is component),
            None,
        )


