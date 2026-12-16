"""Persist the existing image-source declaration in native ROI metadata."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from math import prod

from polystore.roi import ROI
from python_introspect import to_jsonable
from zmqruntime.viewer_protocol import ViewerWireField, ViewerWireValue

from arraypipe.application import Application
from arraypipe.axes.axis_declarations import AxisFamily
from arraypipe.payload.runtime_image_values import ImagePayloadMetadata
from arraypipe.payload.runtime_slice_projection import RuntimeProjectionPlaneMetadata
from arraypipe.source.source_image_identity import SourceComponentMetadata

from math import isfinite
from arraypipe.axes.axis_declarations import StackAxis
from arraypipe.dataset_sources.source_matching import source_component_metadata_items
from arraypipe.dataset_sources.source_voxel_spacing import SourceVoxelSpacing


@dataclass(frozen=True, slots=True)
class ROIFractionalZ:
    """The Z coordinate ImageJ's 2D point shape cannot represent."""

    value: float

    @classmethod
    def field_name(cls) -> str:
        """Application-qualified metadata key persisted beside each ROI."""
        return f"{Application.active().name}_fractional_z"

    def __post_init__(self) -> None:
        if isinstance(self.value, bool) or not isfinite(self.value):
            raise ValueError("ROI fractional Z must be a finite real coordinate.")

    def bind(self, roi: ROI) -> ROI:
        return replace(
            roi, metadata={**roi.metadata, self.field_name(): float(self.value)}
        )

    @classmethod
    def decode(cls, metadata: Mapping[str, object]) -> ROIFractionalZ | None:
        value = metadata.get(cls.field_name())
        if value is None:
            return None
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError("ROI fractional Z must be numeric.")
        return cls(float(value))

    @classmethod
    def source_component_domain(
        cls,
        rois: list[ROI],
        metadata: ImagePayloadMetadata,
    ) -> tuple[SourceComponentMetadata, ...] | None:
        """Derive the point route's ordered Z domain from source-plane provenance."""
        coordinates = tuple(cls.decode(roi.metadata) for roi in rois)
        if not any(coordinate is not None for coordinate in coordinates):
            return None
        if any(coordinate is None for coordinate in coordinates):
            raise ValueError("Point ROI archive mixes 3D and 2D point metadata.")
        planes = metadata.source_provenance.source_image_provenance_planes
        domain = planes.component_metadata
        if not domain or any(plane is None for plane in domain):
            raise ValueError("3D point ROI requires an exact source-plane Z domain.")
        stack_axis = AxisFamily.active().one(StackAxis)
        z_field = stack_axis.name
        if any(z_field not in plane for plane in domain):
            raise ValueError("3D point ROI source planes require z_index metadata.")
        z_values = tuple(plane[z_field] for plane in domain)
        if any(
            isinstance(value, bool) or not isinstance(value, (str, int))
            for value in z_values
        ):
            raise ValueError("3D point ROI source z_index values must be integers.")
        try:
            integer_z = tuple(int(value) for value in z_values)
        except ValueError as exc:
            raise ValueError(
                "3D point ROI source z_index values must be integers."
            ) from exc
        if any(
            str(value).strip() != str(index) and not str(value).strip().isdigit()
            for value, index in zip(z_values, integer_z, strict=True)
        ):
            raise ValueError("3D point ROI source z_index values must be integers.")
        if integer_z != tuple(range(integer_z[0], integer_z[0] + len(domain))):
            raise ValueError(
                "3D point ROI source Z planes must be consecutive and ordered."
            )
        if any(
            coordinate.value < 0 or coordinate.value > len(domain) - 1
            for coordinate in coordinates
        ):
            raise ValueError(
                "3D point ROI Z coordinate lies outside its source planes."
            )
        components = tuple(
            dict(source_component_metadata_items(plane)) for plane in domain
        )
        common_keys = set(components[0]) - {stack_axis}
        if any(
            set(plane) - {stack_axis} != common_keys
            for plane in components
        ):
            raise ValueError("3D point ROI source planes have inconsistent components.")
        if any(
            any(plane[key] != components[0][key] for key in common_keys)
            for plane in components
        ):
            raise ValueError("3D point ROI source planes vary outside Z.")
        spacing = SourceVoxelSpacing.from_source_metadata(domain[0])
        if any(
            SourceVoxelSpacing.from_source_metadata(plane) != spacing
            for plane in domain
        ):
            raise ValueError("3D point ROI source planes have inconsistent calibration.")
        return tuple(domain)



@dataclass(frozen=True, slots=True)
class ROIPlaneMetadata:
    """The original ROI-local plane indices, independent of image pixel axes."""

    metadata: Mapping[str, object]

    @classmethod
    def from_shape_payload(cls, shape: Mapping[str, object]) -> ROIPlaneMetadata:
        metadata = shape.get("metadata")
        return cls(metadata if isinstance(metadata, Mapping) else {})

    def has_plane_metadata(self) -> bool:
        present = ("plane_indices" in self.metadata, "plane_shape" in self.metadata)
        if any(present) and not all(present):
            raise ValueError("ROI plane metadata requires both indices and shape.")
        return all(present)

    def indices(self) -> tuple[int, ...]:
        return self.projection().plane_indices

    def shape(self) -> tuple[int, ...]:
        return self.projection().plane_shape

    def projection(self) -> RuntimeProjectionPlaneMetadata:
        return RuntimeProjectionPlaneMetadata(
            plane_indices=self._tuple_field("plane_indices"),
            plane_shape=self._tuple_field("plane_shape"),
        )

    def _tuple_field(self, field: str) -> tuple[int, ...]:
        value = self.metadata.get(field)
        if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
            raise TypeError(f"ROI plane metadata field {field!r} must be a sequence.")
        return tuple(int(item) for item in value)

    @classmethod
    def common_shape(cls, metadata_items: Sequence[Mapping[str, object]]) -> tuple[int, ...]:
        planes = tuple(cls(metadata) for metadata in metadata_items)
        indexed = tuple(plane for plane in planes if plane.has_plane_metadata())
        if not indexed:
            return ()
        if len(indexed) != len(planes):
            raise ValueError("ROI payload mixes plane-indexed and unindexed shapes.")
        shapes = tuple(plane.shape() for plane in indexed)
        if any(shape != shapes[0] for shape in shapes[1:]):
            raise ValueError(f"ROI payload has inconsistent plane_shape metadata: {shapes!r}.")
        return shapes[0]

    @classmethod
    def source_component_domain(
        cls, rois: Sequence[ROI], metadata: ImagePayloadMetadata,
    ) -> tuple[SourceComponentMetadata, ...] | None:
        shape = cls.common_shape(tuple(roi.metadata for roi in rois))
        if not shape:
            return None
        domain = metadata.source_provenance.source_image_provenance_planes.component_metadata
        if len(domain) != prod(shape) or any(plane is None for plane in domain):
            raise ValueError("Plane-indexed ROI requires its complete source-plane domain.")
        values = cls.component_values(metadata)
        if tuple(len(value) for value in values.values()) != shape and not (
            shape == (1,) and not values
        ):
            raise ValueError("ROI plane shape conflicts with its represented component domain.")
        return tuple(domain)

    @staticmethod
    def component_values(metadata: ImagePayloadMetadata) -> dict[str, tuple[object, ...]]:

        return {
            component: tuple(dict.fromkeys(values))
            for component, values in metadata.source_provenance.varying_plane_component_values(
                AxisFamily.active().axes
            ).items()
        }


@dataclass(frozen=True, slots=True)
class ROIArchiveSourceMetadata:
    """Native ROI sidecar projection bound to one ROI archive sequence."""

    rois: Sequence[ROI]

    @classmethod
    def field_name(cls) -> str:
        """Application-qualified metadata key persisted inside ROI archives."""
        return f"{Application.active().name}_image_payload_metadata"

    def source_component_domain(
        self,
        metadata: ImagePayloadMetadata,
    ) -> tuple[SourceComponentMetadata, ...] | None:
        point_domain = ROIFractionalZ.source_component_domain(self.rois, metadata)
        return (
            point_domain
            if point_domain is not None
            else ROIPlaneMetadata.source_component_domain(self.rois, metadata)
        )

    def stream_item_fields(
        self,
        metadata: ImagePayloadMetadata,
        image_fields: Mapping[str, ViewerWireValue],
    ) -> dict[str, ViewerWireValue]:
        fields = dict(image_fields)
        if ROIPlaneMetadata.source_component_domain(self.rois, metadata) is not None:
            values = ROIPlaneMetadata.component_values(metadata)
            if values:
                fields[ViewerWireField.PLANE_COMPONENT_VALUES.value] = values
        return fields

    def bind(self, metadata: ImagePayloadMetadata) -> list[ROI]:
        encoded = to_jsonable(metadata)
        field_name = self.field_name()
        return [
            replace(roi, metadata={**roi.metadata, field_name: encoded})
            for roi in self.rois
        ]

    def decode(self) -> ImagePayloadMetadata | None:
        """Decode once; external ROI archives may have no application source binding."""
        field_name = self.field_name()
        encoded = [roi.metadata.get(field_name) for roi in self.rois]
        if not any(value is not None for value in encoded):
            return None
        if any(value is None or value != encoded[0] for value in encoded):
            raise ValueError(
                "ROI archive contains missing or conflicting source metadata."
            )
        return ImagePayloadMetadata.from_mapping(encoded[0])

    def geometry(self) -> list[ROI]:
        """Keep transport-only source declarations out of the ROI feature table."""
        return [
            replace(roi, metadata=self.feature_metadata(roi.metadata))
            for roi in self.rois
        ]

    @classmethod
    def feature_metadata(cls, metadata: Mapping[str, object]) -> dict[str, object]:
        """Project features without discarding the transported source record."""
        field_name = cls.field_name()
        return {key: value for key, value in metadata.items() if key != field_name}
