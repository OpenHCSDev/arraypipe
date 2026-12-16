from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import product

from arraypipe.agent.dto.viewer import ViewerWindowLayerState
from arraypipe.axes.viewer_component_coordinates import (
    ComponentValue,
    ViewerComponentValueParser,
)
from arraypipe.axes.viewer_component_system import ComponentValues
from arraypipe.runtime.viewer.viewer_layer_projection import ViewerLayerAxisProjection
from arraypipe.runtime.viewer.viewer_payload_summary import ViewerPayloadSummary
from python_introspect import JsonValue


ComponentIndex = tuple[int, ...]


ComponentIndexSet = set[ComponentIndex]


def _layer_component_values(
    payload: Mapping[str, JsonValue],
    components: Sequence[str],
    *,
    context: str,
) -> ComponentValues:
    component_values: ComponentValues = {}
    for component in components:
        if component not in payload:
            raise ValueError(f"{context} missing component {component!r}.")
        values = payload[component]
        if isinstance(values, str) or not isinstance(values, Sequence):
            raise TypeError(
                f"{context} component {component!r} must be a sequence."
            )
        if not values:
            raise ValueError(f"{context} component {component!r} is empty.")
        component_values[component] = [
            ViewerComponentValueParser.parse(
                value,
                context=f"{context} component {component!r}",
            )
            for value in values
        ]
    return component_values


def _payload_indices(
    projection: ViewerLayerAxisProjection,
    payload_summary: ViewerPayloadSummary,
) -> tuple[ComponentIndex, ...]:
    components = payload_summary.coordinate_components()
    aggregate_values = payload_summary.aggregate_values
    projected_values: list[tuple[ComponentValue, ...]] = []
    for component in projection.projected_axis_components:
        if component in aggregate_values:
            projected_values.append(aggregate_values[component])
        elif component in components:
            projected_values.append((components[component],))
        else:
            raise ValueError(
                f"Viewer payload summary missing stack component {component!r}."
            )
    return tuple(
        projection.coordinate_index(
            {
                **components,
                **dict(
                    zip(
                        projection.projected_axis_components,
                        coordinate_values,
                        strict=True,
                    )
                ),
            },
            context="viewer payload summary",
        )
        for coordinate_values in product(*projected_values)
    )


@dataclass(frozen=True, slots=True)
class ViewerLayerCoordinateCoverage:
    """Concrete stack-coordinate coverage for one viewer layer."""

    viewer_coordinate_count: int
    expected_coordinate_count: int
    payload_coordinate_count: int
    missing_payload_coordinate_count: int
    duplicate_payload_coordinate_count: int
    payload_without_coordinate_count: int

    @property
    def coordinate_gap_count(self) -> int:
        if self.viewer_coordinate_count <= self.expected_coordinate_count:
            return 0
        return self.viewer_coordinate_count - self.expected_coordinate_count

    @property
    def valid(self) -> bool:
        return (
            self.missing_payload_coordinate_count == 0
            and self.duplicate_payload_coordinate_count == 0
            and self.payload_without_coordinate_count == 0
        )

    @classmethod
    def from_layer(
        cls,
        layer: ViewerWindowLayerState,
    ) -> ViewerLayerCoordinateCoverage:
        projection = ViewerLayerAxisProjection(
            projected_axis_components=layer.stack_axes,
            component_values=_layer_component_values(
                layer.axis_component_values,
                layer.stack_axes,
                context="viewer layer axis domains",
            ),
            routed_component_values=_layer_component_values(
                layer.routed_component_values,
                layer.stack_axes,
                context="viewer layer routed domains",
            ),
            routed_component_coordinates=layer.routed_component_coordinates,
            axis_offsets=layer.axis_offsets,
        )
        viewer_coordinate_count = 1
        if projection.projected_axis_components:
            for axis_size in projection.axis_shape():
                viewer_coordinate_count *= axis_size
        expected_indices = projection.expected_indices()
        indices: list[ComponentIndex] = []
        invalid_payload_count = 0
        for payload_summary in layer.payload_summaries:
            try:
                indices.extend(_payload_indices(projection, payload_summary))
            except (TypeError, ValueError):
                invalid_payload_count += 1
        unique_indices = set(indices)
        return cls(
            viewer_coordinate_count=viewer_coordinate_count,
            expected_coordinate_count=len(expected_indices),
            payload_coordinate_count=len(unique_indices),
            missing_payload_coordinate_count=len(expected_indices - unique_indices),
            duplicate_payload_coordinate_count=len(indices) - len(unique_indices),
            payload_without_coordinate_count=invalid_payload_count,
        )
