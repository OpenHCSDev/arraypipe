"""Coordinate projection, cohort join, and metadata operations for RuntimeExecutionAxisScope."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

from arraypipe.axes.axis_declarations import Axis, AxisFamily, PartitionAxis
from arraypipe.axes.component_set import ComponentSet
from arraypipe.dataset_sources.source_matching import (
    source_component_metadata_value,
    with_source_component_metadata,
)
from arraypipe.dataset_sources.source_metadata import (
    SourceMetadataFields,
    SourceMetadataMapping,
    SourceMetadataScalar,
)

RuntimeFixedComponentValues = tuple[tuple[type[Axis], str], ...]


class RuntimeExecutionAxisScopeOpsMixin(ABC):
    """Coordinate formatting, retargeting, cohort joins, and metadata projection."""

    __slots__ = ()

    axis_id: str
    component: type[Axis] | None
    value: SourceMetadataScalar
    fixed_component_values: RuntimeFixedComponentValues

    @classmethod
    @abstractmethod
    def for_axis(cls, axis_id: str) -> Any:
        """Bind one execution axis identifier for unscoped or grouped construction."""

    @staticmethod
    def _canonical_fixed_component_values(
        fixed_component_values: Iterable[
            tuple[type[Axis], SourceMetadataScalar]
        ],
        *,
        group_component: type[Axis] | None,
    ) -> RuntimeFixedComponentValues:
        """Validate and order fixed coordinates before scope construction."""

        normalized_fixed_values: dict[type[Axis], str] = {}
        for component, value in fixed_component_values:
            resolved_component = AxisFamily.active().require(component)
            if issubclass(resolved_component, PartitionAxis):
                raise ValueError(
                    "RuntimeExecutionAxisScope fixed components cannot repeat the "
                    "multiprocessing axis."
                )
            if value is None:
                raise ValueError(
                    "RuntimeExecutionAxisScope fixed component values cannot be None."
                )
            if resolved_component in normalized_fixed_values:
                raise ValueError(
                    "RuntimeExecutionAxisScope fixed components cannot contain "
                    f"duplicate {resolved_component.name!r} identity."
                )
            normalized_fixed_values[resolved_component] = str(value)
        if group_component in normalized_fixed_values:
            raise ValueError(
                "RuntimeExecutionAxisScope group component cannot also be declared "
                "as a fixed component."
            )
        return tuple(
            (component, normalized_fixed_values[component])
            for component in AxisFamily.active().axes
            if component in normalized_fixed_values
        )

    @property
    def component_name(self) -> str | None:
        if self.component is None:
            return None
        return str(self.component.name)

    def require_component_name(self) -> str:
        component_name = self.component_name
        if component_name is None:
            raise ValueError("Runtime component-axis scope has no component.")
        return component_name

    @property
    def value_text(self) -> str | None:
        if self.value is None:
            return None
        return str(self.value)

    def require_value_text(self) -> str:
        value_text = self.value_text
        if value_text is None:
            raise ValueError("Runtime component-axis scope has no value.")
        return value_text

    def value_text_for_component(
        self,
        component: type[Axis],
    ) -> str | None:
        """Return this runtime scope's value for one component axis."""

        resolved_component = AxisFamily.active().require(component)
        return resolved_component.handle_value_text_for_component(self)

    def matches_dynamic_artifact_target(
        self,
        target: Any,
        location: object,
        location_cls: type[Any],
    ) -> bool:
        """Whether this scope matches ``target``'s group component and artifact location."""
        if (
            self.component is not target.input_plan.group_scope.component
            or self.value_text is None
        ):
            return False
        return bool(
            location
            == location_cls(
                path=target.input_plan.path_for_runtime_query(self.value_text),
                backend=target.backend,
            )
        )

    @property
    def has_fixed_components(self) -> bool:
        return bool(self.fixed_component_values)

    def join_execution_cohort(
        self,
        other: Any,
    ) -> Any:
        """Join complete producer coordinates within one consumer execution group.

        An absent fixed coordinate leaves that axis unconstrained. Shared
        coordinates must agree before either correlated row contributes its
        remaining coordinates; fields from conflicting rows are never combined.
        """

        if not isinstance(other, RuntimeExecutionAxisScopeOpsMixin):
            raise TypeError(
                "Execution cohorts require RuntimeExecutionAxisScope values."
            )
        if (self.axis_id, self.component, self.value_text) != (
            other.axis_id,
            other.component,
            other.value_text,
        ):
            return None
        own_fixed = dict(self.fixed_component_values)
        other_fixed = dict(other.fixed_component_values)
        if any(
            own_fixed[component] != other_fixed[component]
            for component in own_fixed.keys() & other_fixed.keys()
        ):
            return None
        merged_fixed = tuple((own_fixed | other_fixed).items())
        return self.__class__.for_axis(self.axis_id).for_optional_component(
            component=self.component,
            value=self.value_text,
            fixed_component_values=merged_fixed,
        )

    @property
    def source_component_values(self) -> RuntimeFixedComponentValues:
        """Return every typed source coordinate represented by this scope."""

        values: list[tuple[type[Axis], str]] = []
        for component in AxisFamily.active().axes:
            value = self.value_text_for_component(component)
            if value is not None:
                values.append((component, value))
        return tuple(values)

    @property
    def presentation_component_values(self) -> RuntimeFixedComponentValues:
        """Return coordinates in a user-facing axis-first order."""

        values = self.source_component_values
        return (
            *(item for item in values if issubclass(item[0], PartitionAxis)),
            *(item for item in values if not issubclass(item[0], PartitionAxis)),
        )

    @property
    def coordinate_label(self) -> str:
        """Return a stable user-facing label without enum representations."""

        return " / ".join(
            f"{component.name}={value}"
            for component, value in self.presentation_component_values
        )

    def _fixed_values_for_retargeting(
        self,
        target_component: type[Axis] | None,
    ) -> dict[type[Axis], str]:
        fixed_values = dict(self.fixed_component_values)
        if self.component is not None and self.component is not target_component:
            existing = fixed_values.get(self.component)
            if existing is not None and existing != self.require_value_text():
                raise ValueError(
                    "Runtime execution group conflicts with its fixed component "
                    f"identity for {self.component.name!r}."
                )
            fixed_values[self.component] = self.require_value_text()
        return fixed_values

    def without_group_coordinate(self) -> Any:
        """Drop the active group coordinate while retaining fixed runtime identity."""
        fixed_values = self._fixed_values_for_retargeting(None)
        return self.__class__.for_axis(self.axis_id).unscoped(
            fixed_component_values=tuple(fixed_values.items()),
        )

    def for_group_coordinate(
        self,
        component: type[Axis],
        value: SourceMetadataScalar,
    ) -> Any:
        """Project this execution identity onto one artifact group coordinate."""

        resolved_component = AxisFamily.active().require(component)
        resolved_name = resolved_component.name
        if value is None:
            raise ValueError(
                "Artifact group component and value must be declared together."
            )
        resolved_value = str(value)
        fixed_values = self._fixed_values_for_retargeting(resolved_component)
        existing = fixed_values.pop(resolved_component, None)
        if existing is not None and existing != resolved_value:
            raise ValueError(
                "Artifact group coordinate conflicts with fixed runtime identity "
                f"for {resolved_name!r}: {existing!r} != "
                f"{resolved_value!r}."
            )
        if (
            self.component is resolved_component
            and self.value_text != resolved_value
        ):
            raise ValueError(
                "Artifact group coordinate conflicts with runtime execution group "
                f"for {resolved_name!r}: {self.value_text!r} != "
                f"{resolved_value!r}."
            )
        return type(self).for_axis(self.axis_id).from_raw(
            component=resolved_component,
            value=resolved_value,
            fixed_component_values=tuple(fixed_values.items()),
        )

    def source_component_metadata(
        self,
        metadata: SourceMetadataMapping | None = None,
    ) -> SourceMetadataMapping:
        """Project scope coordinates while retaining an explicit measured source.

        A measurement's physical source can differ from its object's grouped
        channel. Keep that declared source coordinate; only absent group
        metadata is supplied by this scope. Axis and fixed coordinates must
        agree, and unrepresented coordinates are never invented.
        """

        merged = SourceMetadataFields.composition_snapshot(
            metadata if metadata is not None else {}
        )
        for component, value in self.source_component_values:
            existing = source_component_metadata_value(merged, component)
            if component is self.component and existing is not None:
                continue
            if existing is not None and str(existing) != value:
                raise ValueError(
                    "Runtime execution scope conflicts with source component metadata "
                    f"for {component.name!r}: {existing!r} != {value!r}."
                )
            merged = with_source_component_metadata(merged, component, value)
        return merged

    @property
    def has_value(self) -> bool:
        return False

    @property
    def cache_key(self) -> tuple[tuple[str, str], ...]:
        return tuple(
            (component.name, value)
            for component, value in self.source_component_values
            if not issubclass(component, PartitionAxis)
        )

    @property
    def source_components(self) -> ComponentSet:
        """Return the typed components whose coordinates this scope declares."""

        return ComponentSet.collect(
            (component for component, _value in self.source_component_values)
        )

    def matching_component_plane_indices(
        self,
        component_metadata: Sequence[Mapping[str, object] | None],
    ) -> tuple[int, ...] | None:
        """Select payload planes owned by this scope's typed component value.

        ``None`` means the payload does not declare this component axis. A tuple
        is an exact selection, including the complete plane sequence when every
        plane belongs to the runtime scope.
        """

        return None
