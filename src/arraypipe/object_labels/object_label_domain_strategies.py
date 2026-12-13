from __future__ import annotations

from abc import abstractmethod
from dataclasses import dataclass
from typing import Any

import numpy as np
from arraypipe.registry import BoundNominalTypeKeyedRegistry



class ObjectLabelIdDomainStrategy(
    BoundNominalTypeKeyedRegistry, registry_family=True
):
    """Registered extractor for materially present positive object-label IDs."""

    value_context = "Object-label ID extraction"

    @abstractmethod
    def present_ids(self) -> tuple[int, ...]:
        """Return positive object IDs materially present in the bound label payload."""

    def max_present_id(self) -> int:
        """Return the largest materially present positive object ID."""
        ids = self.present_ids()
        return max(ids) if ids else 0

    @staticmethod
    def positive_ids_from_array(labels: Any) -> tuple[int, ...]:
        """Return positive IDs from one numeric dense object-label array."""

        label_array = np.asarray(labels)
        if not label_array.size or not (
            np.issubdtype(label_array.dtype, np.number)
            or np.issubdtype(label_array.dtype, np.bool_)
        ):
            return ()
        dense_integer_domain = DenseIntegerObjectLabelIdDomain.from_array(label_array)
        if dense_integer_domain is not None:
            return dense_integer_domain.present_ids()
        return tuple(
            (int(object_id) for object_id in np.unique(label_array) if object_id > 0)
        )


@dataclass(frozen=True, slots=True)
class DenseIntegerObjectLabelIdDomain:
    """Exact present-ID extractor for bounded nonnegative dense integer labels."""

    labels: np.ndarray
    max_label: int

    @classmethod
    def from_array(cls, labels: np.ndarray) -> DenseIntegerObjectLabelIdDomain | None:
        if not (
            np.issubdtype(labels.dtype, np.integer)
            or np.issubdtype(labels.dtype, np.bool_)
        ):
            return None
        if labels.size == 0:
            return None
        min_label = int(labels.min())
        if min_label < 0:
            return None
        max_label = int(labels.max())
        if max_label > labels.size:
            return None
        return cls(labels=labels, max_label=max_label)

    def present_ids(self) -> tuple[int, ...]:
        if self.max_label <= 0:
            return ()
        counts = np.bincount(
            np.asarray(self.labels, dtype=np.int64).ravel(),
            minlength=self.max_label + 1,
        )
        present_ids = np.flatnonzero(counts)
        return tuple((int(label_id) for label_id in present_ids if label_id > 0))


class DenseArrayObjectLabelIdDomainStrategy(ObjectLabelIdDomainStrategy):
    """Extract present object IDs from dense NumPy label arrays."""

    value_type = np.ndarray

    def present_ids(self) -> tuple[int, ...]:
        return self.positive_ids_from_array(self.value)


@dataclass(frozen=True, slots=True)
class ConsecutiveObjectLabelIdProjection:
    """Projection from arbitrary positive object IDs to consecutive IDs."""

    labels: np.ndarray
    positive_label_ids: Any

    @classmethod
    def from_dense_array(
        cls, labels: np.ndarray
    ) -> ConsecutiveObjectLabelIdProjection:
        label_array = np.asarray(labels)
        positive_ids = np.unique(label_array[label_array > 0])
        return cls(
            labels=label_array,
            positive_label_ids=positive_ids.astype(np.int64, copy=False),
        )

    @property
    def object_count(self) -> int:
        return int(len(self.positive_label_ids))

    @property
    def has_objects(self) -> bool:
        return self.object_count > 0

    def relabel_numpy_array(
        self, *, dtype: Any | None = None
    ) -> np.ndarray:
        """Apply this ID projection to its bound dense NumPy label array."""
        output_dtype = np.dtype(dtype or self.labels.dtype)
        if not self.has_objects:
            return np.zeros_like(self.labels, dtype=output_dtype)
        if self.labels_are_already_consecutive:
            return self.labels.astype(output_dtype, copy=False)
        if self.lookup_table_is_bounded():
            return self.lookup_table_relabel(output_dtype)
        return self.searchsorted_relabel(output_dtype)

    @property
    def labels_are_already_consecutive(self) -> bool:
        return bool(
            np.array_equal(
                self.positive_label_ids,
                np.arange(1, self.object_count + 1, dtype=np.int64),
            )
        )

    def lookup_table_is_bounded(self) -> bool:
        max_label = int(self.positive_label_ids[-1])
        return max_label <= max(self.labels.size * 2, self.object_count * 16)

    def lookup_table_relabel(self, dtype: Any) -> np.ndarray:
        lookup = np.zeros(int(self.positive_label_ids[-1]) + 1, dtype=dtype)
        lookup[self.positive_label_ids] = np.arange(
            1, self.object_count + 1, dtype=dtype
        )
        return lookup[self.labels]

    def searchsorted_relabel(self, dtype: Any) -> np.ndarray:
        flat = self.labels.reshape(-1)
        remapped = np.zeros(flat.shape, dtype=dtype)
        foreground = flat > 0
        positions = np.searchsorted(self.positive_label_ids, flat[foreground])
        remapped[foreground] = positions.astype(dtype, copy=False) + 1
        return remapped.reshape(self.labels.shape)


class DenseObjectLabelConsecutiveRelabelingStrategy(
    BoundNominalTypeKeyedRegistry, registry_family=True
):
    """Registered backend strategy for consecutive dense object-label IDs."""

    value_context = "Dense object-label consecutive relabeling"

    @abstractmethod
    def relabel(self, *, dtype: Any | None = None) -> object:
        """Return the bound labels with positive IDs remapped to 1..N."""


class NumpyDenseObjectLabelConsecutiveRelabelingStrategy(
    DenseObjectLabelConsecutiveRelabelingStrategy
):
    """Consecutive-ID relabeling for dense NumPy object-label arrays."""

    value_type = np.ndarray

    def relabel(self, *, dtype: Any | None = None) -> np.ndarray:
        if not isinstance(self.value, np.ndarray):
            raise TypeError(
                f"NumpyDenseObjectLabelConsecutiveRelabelingStrategy requires ndarray, got {type(self.value).__name__}."
            )
        return ConsecutiveObjectLabelIdProjection.from_dense_array(
            self.value
        ).relabel_numpy_array(dtype=dtype)
