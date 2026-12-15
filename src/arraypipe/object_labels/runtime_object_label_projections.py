"""Runtime plane projection, alignment, metadata, and identity mixin for ObjectLabelValue."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Hashable
from dataclasses import dataclass
from typing import Any, ClassVar, Self

import numpy as np

from arraypipe.payload.runtime_array_values import ArrayPayloadShape
from arraypipe.artifacts.payloads import PayloadShape
from arraypipe.object_labels.label_declarations import ObjectLabelRepresentation
from arraypipe.object_labels.object_label_storage import (
    ObjectLabelData,
    ObjectLabelStorageStrategy,
    object_label_dense_array,
)
from arraypipe.object_labels.runtime_object_label_domains import (
    ObjectLabelDomain,
    ObjectLabelDomainMetadata,
)
from arraypipe.payload import runtime_image_values
from arraypipe.util.debug_protocols import DebugValueProjector
from arraypipe.payload.runtime_plane_projection import (
    RuntimePlaneAxis,
    RuntimePlaneAxisProjector,
    RuntimePlaneAxisValueProjection,
    RuntimePlaneOutputProjection,
    RuntimeSliceIdentityProjectableValue,
    RuntimeSlicePlaneAxis,
    RuntimeSliceProjectionDeclarationError,
)
from arraypipe.source.source_image_provenance import SourceImageProvenanceFields
from arraypipe.source.source_provenance_requirements import (
    SourceImageProvenanceAddressRequirement,
    SourceImageProvenancePlaneCountRequirement,
)
from arraypipe.dataset_sources.source_spatial_domain import (
    SourceSpatialDomain,
    SourceSpatialDomainFields,
)
from arraypipe.dataset_sources.source_voxel_spacing import SourceVoxelSpacing


@dataclass(kw_only=True)
class ObjectLabelValueProjectionMixin(
    SourceImageProvenanceFields,
    SourceSpatialDomainFields,
    ObjectLabelDomainMetadata,
    runtime_image_values.ImagePayload,
    RuntimeSliceIdentityProjectableValue,
    ABC,
):
    """Shared plane projection, slice alignment, metadata, and identity behavior for ObjectLabelValue."""

    payload_shape: ClassVar[type[PayloadShape]] = ArrayPayloadShape
    representation: ObjectLabelRepresentation
    domain: ObjectLabelDomain
    plane_axis: type[RuntimePlaneAxis]
    parent_image_source_voxel_spacing: SourceVoxelSpacing

    @property
    @abstractmethod
    def labels(self) -> ObjectLabelData:
        """Return this carrier's final object labels."""

    @abstractmethod
    def with_labels(self, labels: ObjectLabelData) -> ObjectLabelValueProjectionMixin:
        """Return this carrier's metadata with replacement labels."""

    @abstractmethod
    def runtime_slice_projection(self) -> RuntimePlaneAxisValueProjection | None:
        """Return the declared plane projection when its planes are runtime slices."""

    @abstractmethod
    def project_source_plane(
        self,
        plane_index: int,
        *,
        labels: ObjectLabelData | None = None,
    ) -> Self:
        """Return measurement labels projected from one declared source plane."""

    @abstractmethod
    def with_source_image_context(
        self, image: runtime_image_values.ImagePayload
    ) -> Self:
        """Return this object-label value with missing provenance filled from image."""

    @abstractmethod
    def with_parent_image_context(
        self,
        image: runtime_image_values.ImagePayload,
    ) -> ObjectLabelValueProjectionMixin:
        """Return this value with missing parent-image spacing filled."""

    def validate_admitted(self) -> None:
        """Override in subclasses that need admission validation."""

    def object_label_domain(self) -> ObjectLabelDomain:
        return self.domain

    def materialization_plane_projection(
        self,
    ) -> RuntimePlaneAxisValueProjection | None:
        return self.declared_plane_projection()

    def __array__(self, dtype: Any | None = None) -> Any:
        return np.asarray(self.labels, dtype=dtype)

    @property
    def data(self) -> np.ndarray:
        """Return dense categorical pixels for image-domain consumers."""
        return object_label_dense_array(self)

    def array_payload_data(self) -> Any:
        return self.labels

    def with_data(self, data: Any) -> ObjectLabelValueProjectionMixin:
        return self.with_labels(data)

    def __len__(self) -> int:
        return len(self.labels)

    @property
    def metadata(self) -> runtime_image_values.ImagePayloadMetadata:
        """Return image-domain metadata carried by this object-label value."""
        return runtime_image_values.ImagePayloadMetadata.for_object_label_domain(
            source_provenance=self.source_provenance,
            source_spatial_domain=self.source_spatial_domain,
            source_voxel_spacing=self.parent_image_source_voxel_spacing,
            plane_axis=self.plane_axis,
        )

    def measurement_reference_image(self) -> runtime_image_values.ImagePayload:
        """Return an image payload in this value's exact object-label domain."""
        labels = object_label_dense_array(self)
        domain_strategy = self.object_label_domain().scope(self)
        metadata = self.metadata.with_source_provenance(
            domain_strategy.measurement_reference_source_provenance()
        )
        return metadata.payload_with(
            np.zeros(labels.shape, dtype=np.float32),
        )

    def declared_plane_projection(self) -> RuntimePlaneAxisValueProjection | None:
        """Return the exact runtime plane axis declared by this label value."""
        domain = self.object_label_domain()
        return domain.scope(self).value_projection()

    def debug_value_facts(
        self,
        plane_projector: DebugValueProjector | None = None,
    ) -> tuple[list[str], RuntimePlaneAxisValueProjection | None]:
        del plane_projector
        domain = self.object_label_domain()
        facts: list[str] = [
            f"representation={self.representation.value!r}",
            f"domain_scope={domain.scope.name!r}",
            f"declared_object_count={domain.declared_object_count!r}",
            f"declared_object_id_count={len(domain.declared_object_ids)}",
            f"declared_object_plane_count={len(domain.declared_object_id_domains)}",
            f"source_plane_count={self.source_provenance.source_plane_count}",
            f"source_image_name_count={len(self.source_image_names)}",
        ]
        projection = self.declared_plane_projection()
        facts.extend(
            (
                f"declared_plane_axis={self.plane_axis.name!r}",
                f"declared_cardinality={None if projection is None else projection.axis_size!r}",
            )
        )
        array_facts, _ = self.debug_array_facts()
        facts.extend(array_facts)
        return facts, projection

    def measurement_planes(self) -> tuple[Any, ...]:
        """Return values projected through the declared label-plane domain."""
        return self.object_label_domain().scope(self).declared_measurement_planes()

    def runtime_slice_plane_count(self) -> int | None:
        """Return the declared runtime-slice plane count, when present."""
        projection = self.runtime_slice_projection()
        return None if projection is None else projection.axis_size

    @property
    def declared_plane_axis(self) -> type[RuntimePlaneAxis]:
        return self.plane_axis

    def _slice_axis_runtime_slice_count(self) -> int | None:
        return self._declared_runtime_slice_count()

    def _declared_runtime_slice_count(self) -> int:
        plane_count = self.declared_plane_count()
        if plane_count is None:
            raise RuntimeSliceProjectionDeclarationError(
                "Runtime-slice object labels have no nominal plane-stack contract."
            )
        return plane_count

    def value_for_slice(
        self, context: RuntimePlaneAxisValueProjection
    ) -> Self:
        if self.plane_axis is not context.axis:
            return self
        plane_count = self.declared_plane_count()
        if plane_count is None:
            raise RuntimeSliceProjectionDeclarationError(
                "Object labels have no nominal plane-stack contract for their "
                f"declared {context.axis.name!r} axis."
            )
        if plane_count != context.axis_size:
            raise ValueError(
                "Object-label runtime plane-axis cardinality mismatch: "
                f"declared {plane_count!r}, execution requires {context.axis_size}."
            )
        source_plane_count = self.source_provenance.source_plane_count
        if source_plane_count not in (0, context.axis_size):
            raise ValueError(
                "Object-label source provenance must be absent or exactly match "
                f"the declared plane axis: {source_plane_count} != {context.axis_size}."
            )
        return self.project_source_plane(context.require_plane_index())

    def aligned_value(self, resolver: Any) -> Any:
        slice_count = self.runtime_slice_plane_count()
        projected: Self = self
        if slice_count is not None:
            if slice_count != resolver.projection_axis.axis_size:
                raise ValueError(
                    "Runtime-slice object-label cardinality must exactly match the "
                    f"declared projection axis: {slice_count} != "
                    f"{resolver.projection_axis.axis_size}."
                )
            projected = self.value_for_slice(resolver.projection_axis)
        return resolver.resolve_source_spatial_value(projected)

    def project_declared_source(self, source_image_name: str) -> Self:
        """Object labels keep their context; image-axis projection does not apply."""
        del source_image_name
        return self

    def can_contextualize_output_plane(self) -> bool:
        """Whether this volume label source can bind an output's undeclared plane axis."""
        return self.metadata.plane_axis.can_contextualize_label_output_plane(self)

    def requires_output_plane_contextualization(
        self,
        output: runtime_image_values.ImagePayload,
        plane_projection: RuntimePlaneOutputProjection,
    ) -> bool:
        """A volume label source binds an output's undeclared plane axis, even at depth one."""
        del output
        return plane_projection.requires_label_output_plane_contextualization(self)

    def contextualize_image_output(
        self,
        output: runtime_image_values.ImagePayload,
        plane_projection: RuntimePlaneOutputProjection,
    ) -> runtime_image_values.ImagePayload:
        """Project an image rendered from these labels onto the invocation plane axis."""
        source_metadata = self.metadata
        if source_metadata.persists_whole_image():
            return source_metadata.derive_payload(self, output)
        return plane_projection.contextualize_label_image_output(self, output)

    def object_label_output(
        self,
        source: Any,
        plane_projection: RuntimePlaneAxisValueProjection | None,
        *,
        build_request_cls: type | None = None,
    ) -> ObjectLabelValueProjectionMixin:
        """Keep this label domain, filling missing source-image context from ``source``."""
        del plane_projection, build_request_cls
        return self.with_source_image_context(source).with_parent_image_context(source)

    def alignment_slices(self) -> tuple[Any, ...]:
        slice_count = self.runtime_slice_plane_count()
        if slice_count is None:
            return (self,)
        projection = RuntimePlaneAxisValueProjection.preserve(
            axis=RuntimeSlicePlaneAxis,
            axis_size=slice_count,
        )
        return tuple(
            self.value_for_slice(projection.selected_plane(index))
            for index in range(slice_count)
        )

    def declared_plane_count(self) -> int | None:
        """Return this value's validated plane-scoped label cardinality."""
        return self.domain.scope.declared_plane_count(self)

    def _validate_plane_source_alignment(self, label_name: str) -> None:
        plane_count = self.declared_plane_count()
        if plane_count is None:
            raise ValueError(
                f"Plane-scoped object labels {label_name!r} require a declared "
                "object-label plane stack."
            )
        SourceImageProvenancePlaneCountRequirement(
            provenance=self.source_provenance,
            expected_count=plane_count,
            label_name=label_name,
        ).validate()
        for plane_index in range(plane_count):
            SourceImageProvenanceAddressRequirement(
                provenance=self.source_provenance.for_source_plane(plane_index),
                label_name=label_name,
                plane_index=plane_index,
            ).validate()

    @property
    def source_image_name(self) -> str | None:
        """Return the semantic source image name when this carrier has one."""
        return None

    @property
    def source_aliases(self) -> tuple[str, ...]:
        """Return source-binding aliases carried by this object-label value."""
        aliases = tuple(
            dict.fromkeys(alias for alias in self.source_image_names if alias)
        )
        if aliases:
            return aliases
        source_image_name = self.source_image_name
        return () if source_image_name is None else (source_image_name,)

    @property
    def dimensions(self) -> tuple[str, ...]:
        """Return schema dimensions carried by native object-label values."""
        return ()

    def with_runtime_slice_identity(
        self,
        *,
        slice_index: int,
        slice_count: int,
    ) -> Self:
        """Return this object-label carrier stamped with execution-slice identity."""
        del slice_index, slice_count
        return self

    def normalize_object_label_metadata(
        self,
        value_label: str,
    ) -> ObjectLabelRepresentation:
        """Normalize shared object-label domain and provenance fields."""
        self.representation = ObjectLabelRepresentation(
            self.representation,
        )
        self.domain.scope.for_ids_per_plane_normalize_object_label_metadata(
            self, value_label
        )
        self.normalize_source_spatial_domain_fields()
        self.normalize_source_provenance_fields()
        ObjectLabelStorageStrategy.for_value(self).validate_representation(
            representation=self.representation,
            value_label=value_label,
        )
        return self.representation

    def object_label_source_spatial_domain(self) -> SourceSpatialDomain:
        """Return this value's source-image coordinate domain."""
        return self.source_spatial_domain.with_value_name(
            runtime_image_values.OBJECT_LABEL_SOURCE_SPATIAL_VALUE_NAME,
        )

    def object_label_semantic_identity(self) -> tuple[tuple[str, Hashable], ...]:
        """Return the declared semantic identity for label-domain batching."""
        source_spatial_domain = self.object_label_source_spatial_domain()
        return (
            ("carrier", (type(self).__module__, type(self).__qualname__)),
            ("representation", self.representation),
            ("domain", self.object_label_domain()),
            ("plane_axis", self.plane_axis),
            ("source_provenance", self.source_provenance.equality_identity),
            (
                "source_spatial_domain",
                (
                    source_spatial_domain.origin_yx,
                    source_spatial_domain.source_shape_yx,
                    repr(source_spatial_domain.fill_value),
                    source_spatial_domain.value_name,
                ),
            ),
        )

    def object_label_dense_projection_identity(
        self,
    ) -> tuple[tuple[str, Hashable], ...]:
        """Return label identity for caches that already hold aligned dense data."""
        return (
            ("carrier", (type(self).__module__, type(self).__qualname__)),
            ("representation", self.representation),
            ("domain", self.object_label_domain()),
            ("plane_axis", self.plane_axis),
            ("source_provenance", self.source_provenance.equality_identity),
        )

    def profile_payload_shape(self) -> tuple[int, ...] | None:
        return ObjectLabelStorageStrategy.for_value(self).label_shape()

    def dense_label_array(self) -> Any:
        return object_label_dense_array(self)

    def source_payload_for_label_projection(
        self,
        source_payload: Any,
        *,
        raw_labels: Any,
        dense_array_fn: Callable[[Any], Any],
    ) -> Any:
        del raw_labels, dense_array_fn
        return source_payload

    def projected_label_output(
        self,
        projected_payload: Any,
    ) -> Any:
        return projected_payload

    def object_label_semantic_identity_items(
        self,
    ) -> tuple[tuple[str, Hashable], ...]:
        return (("object_labels", self.object_label_semantic_identity()),)
