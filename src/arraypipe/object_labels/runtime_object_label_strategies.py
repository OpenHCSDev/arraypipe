from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any, cast

import numpy as np
from arraypipe.object_labels.label_declarations import ObjectLabelRepresentation
from arraypipe.object_labels.object_label_domain_strategies import ObjectLabelIdDomainStrategy
from arraypipe.object_labels.object_label_storage import (
    ObjectLabelData,
    ObjectLabelStorageStrategy,
)
from arraypipe.object_labels.runtime_object_label_domains import (
    ObjectLabelDomain,
    ObjectLabelDomainMetadataStrategy,
)
from arraypipe.object_labels.runtime_object_labels import ObjectLabelValue
from arraypipe.object_labels.runtime_sparse_labels import SparseIJVLabelRows


class ObjectLabelDataDomainMetadataStrategy(ObjectLabelDomainMetadataStrategy):
    """Dense and sparse label data declares no independent identity domain."""

    value_type = (np.ndarray, SparseIJVLabelRows)

    def object_label_domain(self, value: object) -> ObjectLabelDomain:
        del value
        return ObjectLabelDomain()


class ObjectLabelValueIdDomainStrategy(ObjectLabelIdDomainStrategy):
    """Extract present object IDs from nominal object-label values."""

    value_type = ObjectLabelValue

    def present_ids(self, labels: Any) -> tuple[int, ...]:
        label_value = cast(ObjectLabelValue, labels)
        return ObjectLabelIdDomainStrategy.for_value(label_value.labels).present_ids(
            label_value.labels
        )


class ObjectLabelValueStorageStrategy(ObjectLabelStorageStrategy):
    """ObjectLabelValue delegates storage behavior to its label-data authority."""

    value_type = ObjectLabelValue

    @staticmethod
    def label_data(labels: object) -> ObjectLabelData:
        label_value = cast(ObjectLabelValue, labels)
        if isinstance(label_value.labels, ObjectLabelValue):
            raise TypeError(
                f"{type(label_value).__name__}.labels requires label data, not "
                "another ObjectLabelValue. Pass its variant_data explicitly instead."
            )
        return label_value.labels

    def storage_representation(self) -> ObjectLabelRepresentation:
        label_data = self.label_data(self.labels)
        return ObjectLabelStorageStrategy.for_value(label_data).storage_representation(
            )

    def dense_data(
        self,
        *,
        source_spatial_shape_yx: tuple[int, int] | None,
    ) -> np.ndarray:
        del source_spatial_shape_yx
        label_value = cast(ObjectLabelValue, self.labels)
        label_data = self.label_data(label_value)
        return ObjectLabelStorageStrategy.for_value(label_data).dense_data(
            source_spatial_shape_yx=label_value.source_spatial_domain.source_shape_yx,
        )

    def rendering_layers(
        self, *, source_spatial_shape_yx: tuple[int, int] | None,
    ) -> tuple[np.ndarray, ...]:
        del source_spatial_shape_yx
        value = cast(ObjectLabelValue, self.labels)
        data = self.label_data(value)
        return ObjectLabelStorageStrategy.for_value(data).rendering_layers(
            source_spatial_shape_yx=value.source_spatial_shape_yx,
        )

    def sparse_ijv_rows(self) -> SparseIJVLabelRows:
        label_data = self.label_data(self.labels)
        return ObjectLabelStorageStrategy.for_value(label_data).sparse_ijv_rows(
            )

    def axis_centers(
        self, *, domain: Sequence[int]
    ) -> tuple[tuple[np.ndarray, ...], np.ndarray]:
        label_data = self.label_data(self.labels)
        return ObjectLabelStorageStrategy.for_value(label_data).axis_centers(
            domain=domain
        )

    def stack_planes(
        self,
        planes: Sequence[object],
        memory_type: str,
    ) -> ObjectLabelData:
        label_data = tuple(self.label_data(value) for value in planes)
        if not label_data:
            raise ValueError("Object-label plane stacking requires values.")
        return ObjectLabelStorageStrategy.for_value(label_data[0]).stack_planes(
            label_data,
            memory_type,
        )

    def validate_representation(
        self,
        *,
        representation: ObjectLabelRepresentation,
        value_label: str,
    ) -> None:
        label_value = cast(ObjectLabelValue, self.labels)
        label_value.variant_data.validate_representation(
            representation=representation,
            value_label=value_label,
        )

    def validate_plane_count(
        self,
        *,
        plane_count: int,
        context: str,
    ) -> None:
        label_data = self.label_data(self.labels)
        ObjectLabelStorageStrategy.for_value(label_data).validate_plane_count(
            plane_count=plane_count,
            context=context,
        )

    def project_planes(
        self,
        plane_indices: tuple[int, ...],
    ) -> ObjectLabelData:
        label_data = self.label_data(self.labels)
        return ObjectLabelStorageStrategy.for_value(label_data).project_planes(
            plane_indices,
        )

    def project_plane(
        self,
        plane_index: int,
    ) -> ObjectLabelData:
        label_data = self.label_data(self.labels)
        return ObjectLabelStorageStrategy.for_value(label_data).project_plane(
            plane_index,
        )

    def matching_variant(
        self,
        variant: object,
        replacement: object,
    ) -> object | None:
        return ObjectLabelStorageStrategy.for_value(variant).matching_variant(
            variant,
            replacement,
        )

    def label_shape(self) -> tuple[int, ...] | None:
        return cast(ObjectLabelValue, self.labels).variant_data.shape

    def build_dense_label_value(
        self,
        replacement: ObjectLabelData,
        *,
        declared_domain: Any,
        representation: ObjectLabelRepresentation | None,
        source_spatial_domain: Any,
        default_builder: Callable[[], Any],
    ) -> ObjectLabelValue:
        return cast(ObjectLabelValue, self.labels).build_dense_label_value(
            replacement,
            declared_domain=declared_domain,
            representation=representation,
            source_spatial_domain=source_spatial_domain,
            default_builder=default_builder,
        )
