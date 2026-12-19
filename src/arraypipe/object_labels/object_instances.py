"""Nominal object-instance identities and their directed relationship domains."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Self, SupportsIndex, SupportsInt, cast

from arraypipe.measurements.runtime_measurements import MeasurementRowAxisField


@dataclass(frozen=True)
class ObjectInstanceKey(ABC):
    """One positive object identity; the member owns its plane semantics."""

    object_id: int
    slice_index: int | None = field(init=False, default=None)

    def __post_init__(self) -> None:
        object_id = int(self.object_id)
        if object_id <= 0:
            raise ValueError('ObjectInstanceKey.object_id must be positive.')
        object.__setattr__(self, 'object_id', object_id)

    @classmethod
    def from_id(
        cls, object_id: int, slice_index: int | None = None,
    ) -> ObjectInstanceKey:
        """Decode the externally supplied optional plane into its nominal member."""
        if slice_index is None:
            return PayloadObjectInstanceKey(object_id)
        return PlaneObjectInstanceKey(object_id, slice_index)

    @classmethod
    def from_measurement_row(
        cls,
        row: Mapping[str, object],
        object_id: int,
        *,
        slice_index_field: MeasurementRowAxisField = MeasurementRowAxisField.SLICE_INDEX,
    ) -> ObjectInstanceKey:
        raw_slice_index = row.get(slice_index_field.value)
        if raw_slice_index is not None and str(raw_slice_index).strip() != '':
            return cls.from_id(object_id, int(cast(
                str | bytes | bytearray | SupportsInt | SupportsIndex, raw_slice_index,
            )))
        return cls.from_id(object_id)

    @abstractmethod
    def required_slice_index(self) -> int:
        """Return this identity's explicit plane or report that none was supplied."""

    @property
    @abstractmethod
    def sort_key(self) -> tuple[bool, int, int]:
        """Stable ordering with plane-indexed keys before payload-wide keys."""

    @abstractmethod
    def slice_index_tuple(self) -> tuple[int, ...]:
        """The zero- or one-element plane identity contributed by this key."""

    @classmethod
    def slice_indexes_of(cls, keys: Iterable[ObjectInstanceKey]) -> tuple[int, ...]:
        return tuple(dict.fromkeys(
            index for key in keys for index in key.slice_index_tuple()
        ))

    @classmethod
    def domain(
        cls, object_ids: Iterable[int], *, slice_index: int | None = None,
    ) -> tuple[ObjectInstanceKey, ...]:
        return tuple(cls.from_id(object_id, slice_index) for object_id in object_ids)


class PayloadObjectInstanceKey(ObjectInstanceKey):
    """A payload-wide object identity, without an invented plane index."""

    def required_slice_index(self) -> int:
        raise ValueError('Object instance requires an explicit image or slice identity.')

    @property
    def sort_key(self) -> tuple[bool, int, int]:
        return (True, -1, self.object_id)

    def slice_index_tuple(self) -> tuple[int, ...]:
        return ()


@dataclass(frozen=True)
class PlaneObjectInstanceKey(ObjectInstanceKey):
    """An object identity inside one explicitly supplied nonnegative plane."""

    slice_index: int = field()

    def __post_init__(self) -> None:
        super().__post_init__()
        slice_index = int(self.slice_index)
        if slice_index < 0:
            raise ValueError('ObjectInstanceKey.slice_index cannot be negative.')
        object.__setattr__(self, 'slice_index', slice_index)

    def required_slice_index(self) -> int:
        return self.slice_index

    @property
    def sort_key(self) -> tuple[bool, int, int]:
        return (False, self.slice_index or -1, self.object_id)

    def slice_index_tuple(self) -> tuple[int, ...]:
        return (self.slice_index,)


@dataclass(frozen=True)
class ObjectInstanceRelationship:
    """Directed relationships retaining both object and optional plane identities."""

    source_keys: tuple[ObjectInstanceKey, ...]
    target_keys: tuple[ObjectInstanceKey, ...]
    slice_count: int | None = None

    @classmethod
    def from_id_columns(
        cls,
        source_ids: Iterable[int],
        target_ids: Iterable[int],
        *,
        slice_indices: Iterable[int] = (),
        slice_count: int | None = None,
    ) -> ObjectInstanceRelationship:
        source_values = tuple(int(value) for value in source_ids)
        target_values = tuple(int(value) for value in target_ids)
        if len(source_values) != len(target_values):
            raise ValueError(
                'ObjectInstanceRelationship source_ids and target_ids must have equal '
                f'length, got {len(source_values)} and {len(target_values)}.'
            )
        plane_values = tuple(int(value) for value in slice_indices)
        if plane_values and len(plane_values) != len(source_values):
            raise ValueError(
                'ObjectInstanceRelationship slice_indices must be empty or match id '
                f'columns, got {len(plane_values)} for {len(source_values)}.'
            )
        count = None if slice_count is None else int(slice_count)
        if count is not None and count < 0:
            raise ValueError('ObjectInstanceRelationship.slice_count cannot be negative.')
        sources: list[ObjectInstanceKey] = []
        targets: list[ObjectInstanceKey] = []
        for index, (source, target) in enumerate(zip(source_values, target_values, strict=True)):
            plane = plane_values[index] if plane_values else None
            if source > 0 and target > 0:
                sources.append(ObjectInstanceKey.from_id(source, plane))
                targets.append(ObjectInstanceKey.from_id(target, plane))
        return cls(tuple(sources), tuple(targets), count)

    def source_domain(
        self, object_count: int = 0, *, declared_keys: Iterable[ObjectInstanceKey] = (),
    ) -> tuple[ObjectInstanceKey, ...]:
        return self._domain(self.source_keys, object_count=object_count,
                            slice_count=self.slice_count or 0, declared_keys=declared_keys)

    def target_domain(
        self, object_count: int = 0, *, declared_keys: Iterable[ObjectInstanceKey] = (),
    ) -> tuple[ObjectInstanceKey, ...]:
        return self._domain(self.target_keys, object_count=object_count,
                            slice_count=self.slice_count or 0, declared_keys=declared_keys)

    def child_keys_by_parent(
        self, *, source_object_count: int = 0,
        declared_source_keys: Iterable[ObjectInstanceKey] = (),
    ) -> dict[ObjectInstanceKey, tuple[ObjectInstanceKey, ...]]:
        children: dict[ObjectInstanceKey, list[ObjectInstanceKey]] = {
            key: [] for key in self.source_domain(
                source_object_count, declared_keys=declared_source_keys,
            )
        }
        for source, target in zip(self.source_keys, self.target_keys, strict=True):
            children.setdefault(source, []).append(target)
        return {
            source: tuple(sorted(targets, key=lambda key: key.sort_key))
            for source, targets in sorted(children.items(), key=lambda item: item[0].sort_key)
        }

    def reverse_endpoints(self) -> Self:
        return type(self)(self.target_keys, self.source_keys, self.slice_count)

    def parent_key_by_child(self) -> dict[ObjectInstanceKey, ObjectInstanceKey]:
        return dict(zip(self.target_keys, self.source_keys, strict=True))

    @staticmethod
    def _domain(
        keys: tuple[ObjectInstanceKey, ...], *, object_count: int, slice_count: int,
        declared_keys: Iterable[ObjectInstanceKey],
    ) -> tuple[ObjectInstanceKey, ...]:
        declared = tuple(declared_keys)
        if declared:
            merged = dict.fromkeys(declared)
            merged.update(dict.fromkeys(keys))
            return tuple(sorted(merged, key=lambda key: key.sort_key))
        if object_count <= 0 and keys:
            return tuple(sorted(dict.fromkeys(keys), key=lambda key: key.sort_key))
        maximum = max(max((key.object_id for key in keys), default=0), int(object_count))
        if maximum <= 0:
            return ()
        planes = (tuple(range(slice_count)) if slice_count > 1 else ()) or (
            ObjectInstanceKey.slice_indexes_of(keys)
        )
        if not planes:
            return ObjectInstanceKey.domain(range(1, maximum + 1))
        return tuple(
            key for plane in planes
            for key in ObjectInstanceKey.domain(range(1, maximum + 1), slice_index=plane)
        )


@dataclass(frozen=True)
class ObjectLabelInstanceDomains:
    """Per-artifact instance domains derived from declared per-plane object IDs."""

    domains_by_name: Mapping[str, tuple[ObjectInstanceKey, ...]]

    @classmethod
    def from_named_plane_domains(
        cls, named_plane_domains: Iterable[tuple[str, tuple[tuple[int, ...], ...]]],
    ) -> ObjectLabelInstanceDomains:
        domains: dict[str, dict[ObjectInstanceKey, None]] = {}
        for name, plane_domains in named_plane_domains:
            planes = (None,) if len(plane_domains) <= 1 else tuple(range(len(plane_domains)))
            domain = domains.setdefault(str(name), {})
            for plane, object_ids in zip(planes, plane_domains, strict=True):
                for object_id in object_ids:
                    domain[ObjectInstanceKey.from_id(object_id, plane)] = None
        return cls({name: tuple(sorted(domain, key=lambda key: key.sort_key))
                    for name, domain in domains.items()})
