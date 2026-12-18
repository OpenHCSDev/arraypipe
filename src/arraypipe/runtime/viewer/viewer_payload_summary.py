from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from enum import Enum
from typing import Self, TypeAlias

from arraypipe.axes.viewer_component_coordinates import ViewerComponentMetadataPayload
from arraypipe.runtime.viewer.viewer_array_summary import (
    ViewerArrayStatistics, ViewerArrayValueSummary, ViewerShapeCoordinateBounds,
)
from arraypipe.runtime.viewer.viewer_measurement_controls import ViewerScalar
from arraypipe.runtime.viewer.viewer_protocol import (
    VIEWER_FIELD_ABSENT,
    ViewerFieldAbsent,
    ViewerProjectionRecord,
)
from polystore.streaming_constants import StreamingDataType
from pydantic import StrictInt
from python_introspect import JsonObject, JsonValue, to_jsonable
from arraypipe.dataset_sources.source_voxel_spacing import SourceVoxelSpacing
from zmqruntime.viewer_protocol import ViewerSourceSpatialDomainPayload


ViewerComponentValue: TypeAlias = ViewerScalar | tuple[ViewerScalar, ...]




@dataclass(frozen=True, kw_only=True)
class ViewerPayloadSummary(ViewerArrayStatistics):
    """One original native summary; no agent-side mirror or raw-map carrier."""

    aggregate_component_values: Mapping[str, tuple[ViewerComponentValue, ...]] | None | ViewerFieldAbsent = VIEWER_FIELD_ABSENT

    item_count: StrictInt | ViewerFieldAbsent = VIEWER_FIELD_ABSENT
    shape_payload_count: StrictInt | ViewerFieldAbsent = VIEWER_FIELD_ABSENT
    missing_source_spatial_shape_count: StrictInt | ViewerFieldAbsent = VIEWER_FIELD_ABSENT
    shape_coordinate_count: StrictInt | ViewerFieldAbsent = VIEWER_FIELD_ABSENT
    shape_out_of_source_bounds_count: StrictInt | ViewerFieldAbsent = VIEWER_FIELD_ABSENT
    shape_coordinate_bounds_yx: ViewerShapeCoordinateBounds | ViewerFieldAbsent = VIEWER_FIELD_ABSENT

    source_voxel_spacing: SourceVoxelSpacing | None | ViewerFieldAbsent = VIEWER_FIELD_ABSENT
    spatial_origin_yx: tuple[StrictInt, StrictInt] | None | ViewerFieldAbsent = VIEWER_FIELD_ABSENT
    source_spatial_shape_yx: tuple[StrictInt, StrictInt] | None | ViewerFieldAbsent = VIEWER_FIELD_ABSENT

    data_type: str | ViewerFieldAbsent = VIEWER_FIELD_ABSENT
    path: str | ViewerFieldAbsent = VIEWER_FIELD_ABSENT
    components: JsonObject | ViewerFieldAbsent = VIEWER_FIELD_ABSENT
    payload_type: str | ViewerFieldAbsent = VIEWER_FIELD_ABSENT

    def coordinate_components(self) -> Mapping[str, ViewerComponentValue]:

        if self.components is VIEWER_FIELD_ABSENT:
            raise ValueError("Viewer payload summary missing components.")
        return ViewerComponentMetadataPayload.component_map(
            self.components, context="viewer payload summary",
        )

    @property
    def component_labels(self) -> tuple[str, ...]:
        return tuple(self.optional(self.components) or {})

    def require_full_image_window(self) -> None:
        try:
            shape = self.require_positive_shape(rank=3)
            source_shape = self.require_uncropped_source_shape()
        except ValueError as error:
            raise ValueError("Image record requires an explicit full three-axis image window.") from error
        if source_shape != shape[-2:]:
            raise ValueError("Image record requires an explicit full three-axis image window.")

    @property
    def full_image_plane_count(self) -> int:
        self.require_full_image_window()
        return self.shape[0]

    @property
    def voxel_spacing(self) -> SourceVoxelSpacing:
        """Retain declared calibration, with unspecified spacing for legacy records."""
        return self.optional(self.source_voxel_spacing) or SourceVoxelSpacing()

    @property
    def source_domain(self) -> ViewerSourceSpatialDomainPayload:
        return ViewerSourceSpatialDomainPayload(
            origin_yx=self.optional(self.spatial_origin_yx),
            source_shape_yx=self.optional(self.source_spatial_shape_yx),
        )

    def require_uncropped_source_shape(self) -> tuple[int, int]:
        domain = self.source_domain
        if domain.origin_yx != (0, 0):
            raise ValueError("Image record requires explicit uncropped pixel placement.")
        return domain.required_source_shape_yx(source_label="image record")

    def returned_member_count(self, returned_count: int) -> int:
        return (returned_count if self.shape_payload_count is VIEWER_FIELD_ABSENT
                else self.shape_payload_count)

    def wire_overrides(self) -> JsonObject:
        overrides = super().wire_overrides()
        if self.shape_coordinate_bounds_yx is not VIEWER_FIELD_ABSENT:
            overrides["shape_coordinate_bounds_yx"] = self.shape_coordinate_bounds_yx.to_wire_mapping()
        return overrides

    @property
    def aggregate_values(self) -> Mapping[str, tuple[ViewerComponentValue, ...]]:
        return self.optional(self.aggregate_component_values) or {}

    def validate_record(self) -> None:
        super().validate_record()
        if any(not values for values in self.aggregate_values.values()):
            raise ValueError("Viewer aggregate component domains must not be empty.")

    def require_plane_components(self) -> Mapping[str, tuple[ViewerComponentValue, ...]]:
        if self.aggregate_component_values is VIEWER_FIELD_ABSENT or self.aggregate_component_values is None:
            raise ValueError("Image record requires its explicit plane component domain.")
        return self.aggregate_component_values


@dataclass(frozen=True, kw_only=True)
class ViewerPathComponentsFields:
    """Shared path and coordinate component metadata for viewer payload records."""

    path: str
    components: JsonObject


@dataclass(frozen=True, kw_only=True)
class ViewerPayloadContent(ViewerPathComponentsFields, ViewerProjectionRecord):
    """Shared content on the original native payload and its sample projection."""

    data_type: str
    axis_indices: tuple[StrictInt, ...] = ()
    aggregate_axis_indices: tuple[StrictInt, ...] = ()
    summary: ViewerPayloadSummary = field(default_factory=ViewerPayloadSummary)
    array_values: tuple[JsonValue, ...] = ()
    array_value_summary: ViewerArrayValueSummary = field(default_factory=ViewerArrayValueSummary)

    @classmethod
    def image_payloads(
        cls, payloads: Iterable[ViewerPayloadContent]
    ) -> tuple[ViewerPayloadContent, ...]:
        return tuple(
            payload
            for payload in payloads
            if payload.data_type == StreamingDataType.IMAGE.value
        )

    def wire_overrides(self) -> JsonObject:
        return super().wire_overrides() | {
            "summary": self.summary.to_wire_mapping(),
            "array_value_summary": self.array_value_summary.to_wire_mapping(),
        }


@dataclass(frozen=True, kw_only=True)
class ViewerPayloadRecord(ViewerPayloadContent):
    route_key: str
    shape_payloads: tuple[JsonObject, ...] = ()

    @property
    def roi_payload_records(self) -> tuple[Self, ...]:
        """Contribute ROI records through an inherited producer capability hook."""
        return (self,) if self.data_type == StreamingDataType.SHAPES.value else ()


class ViewerPayloadField(str, Enum):
    """Viewer layer payload-record response fields."""

    ROUTE_KEY = "route_key"
    DATA_TYPE = "data_type"
    PATH = "path"
    COMPONENTS = "components"
    AXIS_INDICES = "axis_indices"
    AGGREGATE_AXIS_INDICES = "aggregate_axis_indices"
    SUMMARY = "summary"
    ARRAY_VALUES = "array_values"
    ARRAY_VALUE_SUMMARY = "array_value_summary"
    SHAPE_PAYLOADS = "shape_payloads"


def semantic_roi_identity_from_metadata(metadata: Mapping) -> object:
    """Return a hashable semantic ROI identity from ROI metadata."""
    return hashable_json_value(to_jsonable(metadata))


def hashable_json_value(jsonable: JsonValue) -> object:
    """Freeze an encoded value: mappings become sorted pairs, lists tuples."""
    if isinstance(jsonable, Mapping):
        return tuple(
            sorted((key, hashable_json_value(item)) for key, item in jsonable.items())
        )
    if isinstance(jsonable, list):
        return tuple(hashable_json_value(item) for item in jsonable)
    return jsonable
