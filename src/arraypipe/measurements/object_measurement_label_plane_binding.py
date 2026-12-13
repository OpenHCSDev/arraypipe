from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, ClassVar

import numpy as np
from arraypipe.measurements.measurement_feature_queries import (
    MeasurementTableFeatureQuery,
    MeasurementValueIndexResult,
)
from arraypipe.object_labels.runtime_object_label_domains import dense_object_label_id_domain
from metaclass_registry import AutoRegisterMeta
from metaclass_registry.strategies import NominalTypeKeyedStrategyMixin


@dataclass(frozen=True, kw_only=True)
class ObjectMeasurementLabelPlaneBinding(MeasurementTableFeatureQuery):
    """Bind one object measurement feature onto a label-plane object domain."""

    labels: object

    @property
    def object_domain(self) -> tuple[int, ...]:
        """Return the object IDs represented by this label plane."""
        return dense_object_label_id_domain(self.labels)

    def values(self) -> Any:
        """Return measurement values aligned to the label-plane domain."""
        policy = ObjectMeasurementLabelPlaneBindingPolicy.for_nominal_value(self)
        if policy is None:
            raise TypeError(
                "No ObjectMeasurementLabelPlaneBindingPolicy registered for "
                f"{type(self).__name__}."
            )
        return policy.values(self)


@dataclass(frozen=True, kw_only=True)
class IndexedObjectMeasurementLabelPlaneBinding(ObjectMeasurementLabelPlaneBinding):
    """Bind an already-indexed measurement feature onto a label plane."""

    indexed_values: MeasurementValueIndexResult


class ObjectMeasurementLabelPlaneBindingPolicy(
    NominalTypeKeyedStrategyMixin,
    ABC,
    metaclass=AutoRegisterMeta,
):
    """Registered alignment policy for object measurements and label planes."""

    __registry_key__ = "value_type_label"
    __skip_if_no_key__ = True
    value_type: ClassVar[type[object] | tuple[type[object], ...] | None] = None
    value_type_label: ClassVar[str | None] = None

    @abstractmethod
    def values(self, binding: ObjectMeasurementLabelPlaneBinding) -> Any:
        """Return values aligned to ``binding.object_domain``."""


class DefaultObjectMeasurementLabelPlaneBindingPolicy(
    ObjectMeasurementLabelPlaneBindingPolicy
):
    """Align label-keyed measurements first, then compact positional rows."""

    value_type: ClassVar[type[ObjectMeasurementLabelPlaneBinding]] = (
        ObjectMeasurementLabelPlaneBinding
    )

    def values(self, binding: ObjectMeasurementLabelPlaneBinding) -> Any:
        values_by_label, positional_values = binding.value_index(
            binding.measurement_tables
        )
        return self.values_for_index(binding, values_by_label, positional_values)

    def values_for_index(
        self,
        binding: ObjectMeasurementLabelPlaneBinding,
        values_by_label: Mapping[int, float],
        positional_values: Sequence[float],
    ) -> Any:
        domain = binding.object_domain
        if not domain:
            return np.array([], dtype=float)
        if values_by_label:
            return np.array([values_by_label.get(label, np.nan) for label in domain])
        if positional_values:
            return np.array(positional_values[: len(domain)])
        if binding.measurement_tables:
            summaries = binding.table_summaries(binding.measurement_tables)
            raise ValueError(
                f"Could not resolve measurement feature {binding.feature_name!r}; "
                f"tables={summaries!r}."
            )
        raise ValueError(
            f"Could not resolve measurement feature {binding.feature_name!r}."
        )


class IndexedObjectMeasurementLabelPlaneBindingPolicy(
    DefaultObjectMeasurementLabelPlaneBindingPolicy
):
    """Align pre-indexed measurements to their label-plane domain."""

    value_type = IndexedObjectMeasurementLabelPlaneBinding

    def values(self, binding: ObjectMeasurementLabelPlaneBinding) -> Any:
        if not isinstance(binding, IndexedObjectMeasurementLabelPlaneBinding):
            raise TypeError(
                "IndexedObjectMeasurementLabelPlaneBindingPolicy requires "
                "IndexedObjectMeasurementLabelPlaneBinding."
            )
        values_by_label, positional_values = binding.indexed_values
        return self.values_for_index(binding, values_by_label, positional_values)
