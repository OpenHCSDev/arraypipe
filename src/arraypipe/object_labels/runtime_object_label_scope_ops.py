"""Plane-scoped runtime alignment and provenance operations for ObjectLabelDomainScope."""

from __future__ import annotations

from typing import Any

from arraypipe.payload import runtime_image_values
from arraypipe.payload.runtime_plane_projection import (
    RuntimePlaneAxisValueProjection,
    RuntimeSlicePlaneAxis,
)
from arraypipe.source.source_image_provenance import SourceImageProvenance
from arraypipe.source.source_provenance_requirements import (
    SourcePlaneIndexedProvenanceExpansion,
)
from arraypipe.source.source_spatial_domain_adapters import (
    SourceSpatialDomainAdapter,
)


class ObjectLabelDomainScopeOpsMixin:
    """Default plane-scoped alignment, provenance, and row-domain helpers."""

    labels: Any

    @classmethod
    def for_ids_per_plane_normalize_object_label_metadata(
        cls, owner: Any, value_label: str
    ) -> None:
        """Answer ids_per_plane branch for ObjectLabelValue.normalize_object_label_metadata."""
        owner.plane_axis.require_leading_data(
            f"{value_label} plane-scoped labels require a declared plane axis."
        )
        declared_domains = owner.domain.declared_object_id_domains
        owner.variant_data.validate_plane_count(len(declared_domains), value_label)

    @classmethod
    def for_ids_per_plane_object_label_reference_image(
        cls,
        label_payload: Any,
        request: Any,
        measurement_image_source_spatial_adapter: Any,
    ) -> Any:
        """Answer ids_per_plane branch for MeasurementImageLabelAlignmentRequest.object_label_reference_image."""
        label_payload.plane_axis.require_leading_data(
            f"Object-label reference alignment has no behavior declared for scope={cls!r}, plane_axis={label_payload.plane_axis!r}."
        )
        label_domain_adapter = SourceSpatialDomainAdapter.for_value(label_payload)
        if label_domain_adapter is None:
            raise TypeError(
                f"Object-label reference alignment requires a SourceSpatialDomainAdapter for {type(label_payload).__name__}."
            )
        image_domain_adapter = measurement_image_source_spatial_adapter(request.image)
        if image_domain_adapter is None:
            raise TypeError(
                "Object-label reference alignment requires an image source domain adapter."
            )
        return request.image.with_pixels(
            label_domain_adapter.extract_source_array(
                request.image_array,
                spatial_axes_yx=image_domain_adapter.spatial_axes_yx,
            )
        )

    @classmethod
    def for_ids_per_plane_object_label_source_context_provenance(
        cls,
        label: Any,
        image: Any,
        label_provenance: SourceImageProvenance,
        image_provenance: SourceImageProvenance,
    ) -> SourceImageProvenance:
        """Answer ids_per_plane branch for object_label_source_context_provenance."""
        plane_count = label.declared_plane_count()
        if plane_count is None:
            raise ValueError(
                "Plane-scoped object-label source context requires a declared label-plane count."
            )
        if image_provenance.source_plane_count == 0:
            if plane_count == 1:
                image_provenance = runtime_image_values.ImagePayloadMetadata.compose(
                    (image,), mode=RuntimeSlicePlaneAxis
                ).source_provenance
            else:
                image_provenance = SourcePlaneIndexedProvenanceExpansion(
                    image_provenance, expected_plane_count=plane_count
                ).expanded()
        return image_provenance.with_missing_from(
            label_provenance
        ).with_common_scalar_identity_from_planes()

    @classmethod
    def for_ids_per_plane_with_measurement_labels(
        cls,
        owner: Any,
        variants: Any,
        object_label_validate_plane_count: Any,
    ) -> None:
        """Answer ids_per_plane branch for ObjectLabelValue.with_measurement_labels."""
        plane_count = owner.declared_plane_count()
        if plane_count is None:
            raise ValueError(
                "Plane-scoped object-label replacement has no declared plane count."
            )
        object_label_validate_plane_count(
            variants.labels,
            plane_count=plane_count,
            context="Object-label measurement replacement",
        )

    @classmethod
    def require_plane_scoped(cls, message: str) -> None:
        """Reject operations that require per-plane object-label domains."""
        del message

    def slice_aligned_image_execution_mode(
        self,
        default: Any,
        *,
        runtime_slice_count: Any = None,
    ) -> Any:
        """Choose image execution mode for slice-aligned label inputs."""
        del runtime_slice_count
        return default.for_plane_scoped_labels(self.labels.declared_plane_projection())

    @classmethod
    def alignment_plane_projections(cls, request: Any) -> Any:
        """Return (declared_projection, runtime_projection) for plane-scoped labels."""
        declared_projection = request.label_payload.declared_plane_projection()
        if declared_projection is None:
            raise ValueError(
                "Plane-scoped object labels require a declared local plane projection."
            )
        runtime_projection = request.alignment_runtime_projection()
        if runtime_projection is None:
            return None
        return declared_projection, runtime_projection

    @classmethod
    def collapse_singleton_alignment_image(
        cls,
        image: Any,
        slice_projector: Any,
    ) -> Any:
        """Collapse singleton alignment image stacks when payload-scoped."""
        del slice_projector
        return image

    @classmethod
    def validate_absent_build_plane_projection(cls) -> None:
        """Validate a producer omitting a plane projection against this scope."""
        raise ValueError(
            "Plane-scoped object-label output requires an exact plane projection."
        )

    @classmethod
    def accept_build_plane_projection(
        cls,
        plane_projection: RuntimePlaneAxisValueProjection,
    ) -> RuntimePlaneAxisValueProjection:
        """Validate a producer's declared plane projection against this scope."""
        return plane_projection

    @classmethod
    def declared_plane_count(cls, label_value: Any) -> int | None:
        """Return validated plane-scoped label cardinality."""
        declared_domains = label_value.domain.declared_object_id_domains
        if not declared_domains:
            raise ValueError(
                f"{type(label_value).__name__} declares plane-scoped labels without "
                "one object-ID domain per plane."
            )
        plane_count = len(declared_domains)
        label_value.variant_data.validate_plane_count(
            plane_count, type(label_value).__name__
        )
        return plane_count

    @classmethod
    def validate_source_alignment(cls, label_value: Any, label_name: str) -> None:
        """Validate source alignment for plane-scoped labels."""
        label_value._validate_plane_source_alignment(label_name)

    @classmethod
    def relationship_slice_count(cls, context: Any) -> int | None:
        """Return the plane count for plane-scoped label relationships."""
        plane_counts = tuple(
            labels.declared_plane_count()
            for labels in (context.parent_labels, context.child_labels)
        )
        if any(plane_count is None for plane_count in plane_counts):
            raise ValueError(
                "Plane-scoped object relationships require both endpoints to "
                "declare nominal label-plane stacks."
            )
        if len(set(plane_counts)) != 1:
            raise ValueError(
                "Plane-scoped object relationship endpoints must declare the same "
                f"plane count, got {plane_counts!r}."
            )
        return plane_counts[0]

    @classmethod
    def location_measurement_plane_domains(
        cls,
        rows: Any,
        domain: Any,
    ) -> tuple[tuple[object, tuple[int, ...]], ...]:
        """Return plane-domain pairs for object-location measurement rows."""
        return rows._plane_label_plane_domains(domain)

    @classmethod
    def label_domain_axis_key(
        cls,
        schema: Any,
        label_payload: Any,
        *,
        axis_key: Any,
    ) -> Any:
        """Return the nominal axis key for this label domain scope."""
        return schema._plane_label_domain_axis_key(label_payload, axis_key=axis_key)

    @classmethod
    def child_object_numbers_by_label_id(
        cls,
        rows: Any,
        child_spec: Any,
        *,
        slice_index: int,
        slice_count: int,
    ) -> Any:
        """Fetch object numbers per label ID for one slice or payload."""
        return rows.object_numbers_by_label_id(
            child_spec,
            slice_index=slice_index,
            slice_count=slice_count,
        )

    @classmethod
    def resolve_image_execution_mode(cls, default: Any) -> Any:
        """Resolve the image execution mode required by this label domain scope."""
        return default
