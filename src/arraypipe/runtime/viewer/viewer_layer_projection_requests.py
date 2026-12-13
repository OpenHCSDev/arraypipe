from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TypeAlias

from arraypipe.axes.viewer_component_coordinates import ComponentValue
from arraypipe.axes.viewer_component_system import ComponentValues


ComponentCoordinate: TypeAlias = tuple[ComponentValue, ...]


@dataclass(frozen=True)
class ViewerComponentAxisDomain:
    """One component axis bound to a named viewer component value domain."""

    domain: ViewerComponentValueDomainView
    component: str

    def required_values(self) -> list[ComponentValue]:
        if self.component not in self.domain.values:
            raise ValueError(
                f"{self.domain.domain_name} component domain missing '{self.component}'."
            )
        component_values = self.domain.values[self.component]
        if len(component_values) == 0:
            raise ValueError(
                f"{self.domain.domain_name} component domain for '{self.component}' is empty; "
                f"domain={self.domain.values!r}."
            )
        return component_values

    def require_contains(
        self,
        route_values: Sequence[ComponentValue],
    ) -> None:
        domain_values = self.required_values()
        missing = tuple(value for value in route_values if value not in domain_values)
        if missing:
            raise ValueError(
                f"{self.domain.domain_name} component domain for '{self.component}' does not contain "
                f"route value(s) {missing!r}; domain={domain_values!r}."
            )

    def has_multiple_values(self) -> bool:
        if self.component not in self.domain.values:
            return False
        return len(self.domain.values[self.component]) > 1


@dataclass(frozen=True)
class ViewerComponentValueDomainView:
    """Named view over component values used by layer-axis projection."""

    values: ComponentValues
    domain_name: str

    def for_component(self, component: str) -> ViewerComponentAxisDomain:
        """Bind this component domain view to one component axis."""
        return ViewerComponentAxisDomain(domain=self, component=component)


@dataclass(frozen=True)
class ViewerLayerAxisProjectedComponent:
    """One component axis after route-local projection into viewer coordinates."""

    component: str
    values: list[ComponentValue]
    routed_values: list[ComponentValue]
    axis_offset: int


@dataclass(frozen=True)
class ViewerLayerAxisProjectionStep:
    """Projection decision for one component axis."""

    component: str
    request: ViewerLayerAxisProjectionRequest

    def projected_axis(self) -> ViewerLayerAxisProjectedComponent | None:
        route_values = self.route_domain_values()
        if self.collapses_to_coordinate_singleton(route_values):
            return None
        values, offset = self.project_component_values()
        return ViewerLayerAxisProjectedComponent(
            component=self.component,
            values=values,
            routed_values=list(route_values),
            axis_offset=offset,
        )

    def collapsed_component_values(self) -> list[ComponentValue] | None:
        route_values = self.route_domain_values()
        if not self.collapses_to_coordinate_singleton(route_values):
            return None
        return list(route_values)

    @property
    def route_axis(self) -> ViewerComponentAxisDomain:
        return self.request.route_domain.for_component(self.component)

    @property
    def declared_axis(self) -> ViewerComponentAxisDomain:
        return self.request.declared_domain.for_component(self.component)

    @property
    def viewer_axis(self) -> ViewerComponentAxisDomain:
        return self.request.viewer_domain.for_component(self.component)

    def collapses_to_coordinate_singleton(
        self,
        coordinate_values: Sequence[ComponentValue],
    ) -> bool:
        return len(coordinate_values) == 1 and not (
            self.declared_axis.has_multiple_values()
            or self.viewer_axis.has_multiple_values()
        )

    def route_domain_values(self) -> list[ComponentValue]:
        if not self.request.route_domain.values.get(self.component, []):
            raise ValueError(
                f"route component domain for '{self.component}' is empty; "
                f"route_domain={self.request.route_domain.values!r}; "
                f"declared_domain={self.request.declared_domain.values!r}; "
                f"viewer_domain={self.request.viewer_domain.values!r}."
            )
        route_values = self.route_axis.required_values()
        self.declared_axis.require_contains(route_values)
        self.viewer_axis.require_contains(route_values)
        return route_values

    def project_component_values(self) -> tuple[list[ComponentValue], int]:
        route_values = self.route_domain_values()
        coordinate_values = self.viewer_axis.required_values()
        route_indices = tuple(
            self.viewer_index(value, coordinate_values) for value in route_values
        )
        start_index = min(route_indices)
        stop_index = max(route_indices) + 1
        return list(coordinate_values[start_index:stop_index]), start_index

    def viewer_index(
        self,
        value: ComponentValue,
        viewer_values: Sequence[ComponentValue],
    ) -> int:
        try:
            return list(viewer_values).index(value)
        except ValueError as error:
            raise ValueError(
                f"Route component value {value!r} for '{self.component}' is absent "
                f"from viewer domain {list(viewer_values)!r}."
            ) from error


@dataclass(frozen=True)
class ViewerLayerAxisProjectionRequest:
    """Typed domain bundle for projecting layer-local axes into viewer axes."""

    requested_components: tuple[str, ...]
    route_component_coordinates: tuple[ComponentCoordinate, ...]
    route_domain: ViewerComponentValueDomainView
    viewer_domain: ViewerComponentValueDomainView
    declared_domain: ViewerComponentValueDomainView

    @classmethod
    def from_component_values(
        cls,
        *,
        projected_axis_components: Sequence[str],
        route_component_coordinates: Sequence[Sequence[ComponentValue]] = (),
        route_component_values: ComponentValues,
        viewer_component_values: ComponentValues,
        declared_component_values: ComponentValues,
    ) -> ViewerLayerAxisProjectionRequest:
        return cls(
            requested_components=tuple(projected_axis_components),
            route_component_coordinates=tuple(
                tuple(coordinate) for coordinate in route_component_coordinates
            ),
            route_domain=ViewerComponentValueDomainView(
                route_component_values,
                "route",
            ),
            viewer_domain=ViewerComponentValueDomainView(
                viewer_component_values,
                "viewer",
            ),
            declared_domain=ViewerComponentValueDomainView(
                declared_component_values,
                "declared",
            ),
        )

    def projection_steps(self) -> tuple[ViewerLayerAxisProjectionStep, ...]:
        return tuple(
            ViewerLayerAxisProjectionStep(
                component=component,
                request=self,
            )
            for component in self.requested_components
        )
