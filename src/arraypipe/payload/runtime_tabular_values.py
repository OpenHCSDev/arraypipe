"""Generic columnar and tabular runtime payload values."""

from __future__ import annotations

from arraypipe.artifacts.payloads import PayloadShape, RecordT

from abc import abstractmethod
from collections.abc import (
    Callable,
    Iterable,
    Mapping,
    Sequence,
)
from dataclasses import asdict, dataclass, is_dataclass
from enum import Enum
from typing import Any, TypeAlias

import numpy as np
from arraypipe.util.field_spec import FieldSpec
from arraypipe.payload.runtime_plane_projection import RuntimeSliceProjectableValue
from arraypipe.util.jsonable import Jsonable
from python_introspect import JsonValue, to_jsonable

import arraypipe.payload.numpy_jsonable  # noqa: F401  (numpy values in to_jsonable)


ColumnValues: TypeAlias = Sequence[object] | np.ndarray


class ColumnarRows(RuntimeSliceProjectableValue, Jsonable):
    """Nominal ABC for schema-bearing table payloads exposing named columns."""

    object_row_identity: MeasurementObjectRowIdentity | None = None

    @classmethod
    def matches_value(cls, value: object) -> bool:
        return isinstance(value, cls)

    def to_jsonable(self) -> JsonValue:
        return [to_jsonable(row) for row in self.iter_row_mappings()]

    def value_for_slice(self, context: RuntimePlaneAxisValueProjection) -> Any:
        """Select the rows of one runtime slice through the rows' declared axis."""
        return self

    def flat_row_batches(self) -> tuple[ColumnarRows, ...]:
        """Return the leaf columnar batches carried by this payload."""
        return (self,)

    def map_row_batches(
        self,
        transform: Callable[[ColumnarRows], ColumnarRows],
    ) -> ColumnarRows:
        """Apply ``transform`` to each leaf batch, preserving concatenation structure."""
        return transform(self)

    @property
    def is_declared_object_domain_only(self) -> bool:
        """Whether these rows already cover a declared object measurement domain."""
        return (
            self.covers_declared_object_measurement_domain
            and self.object_row_identity is not None
        )

    @staticmethod
    def column_array(values: ColumnValues) -> np.ndarray:
        """Retain each declared column cell as one atomic array entry.

        Native one-dimensional arrays already carry that representation. Other
        sequences may contain arrays, lists or ragged cells; their row count
        cannot be changed by NumPy's nested-sequence shape discovery.
        """
        if isinstance(values, np.ndarray) and values.ndim == 1:
            return values
        result = np.empty(len(values), dtype=object)
        for index, value in enumerate(values):
            result[index] = value
        return result

    @staticmethod
    def common_object_row_identity(
        row_batches: Iterable[ColumnarRows],
    ) -> MeasurementObjectRowIdentity | None:
        """Return the single object-row identity declared by columnar batches."""
        identities = tuple(
            dict.fromkeys(_item for row_batch in row_batches for _item in row_batch.for_row_batch_common_object_row_identity())
        )
        if len(identities) > 1:
            raise ValueError(
                "Columnar measurement batches declare conflicting object-row "
                f"identities {identities!r}."
            )
        return identities[0] if identities else None

    @property
    @abstractmethod
    def columns(self) -> Any: ...

    @property
    @abstractmethod
    def fields(self) -> tuple[FieldSpec, ...]:
        """Return exact field declarations in physical column order."""

    def validate_fields(self) -> None:
        """Require exact ordered agreement between field and column names."""
        fields = self.fields
        if not isinstance(fields, tuple):
            raise TypeError(
                f"{type(self).__name__}.fields must be a tuple of FieldSpec values."
            )
        if not all(True for field in fields):
            raise TypeError(
                f"{type(self).__name__}.fields must contain only FieldSpec values."
            )
        field_names = tuple(field.name for field in fields)
        if len(field_names) != len(set(field_names)):
            raise ValueError(
                f"{type(self).__name__}.fields contains duplicate names: "
                f"{field_names!r}."
            )
        column_names = tuple(self.columns)
        if field_names != column_names:
            raise ValueError(
                f"{type(self).__name__} field/column names and order must match "
                f"exactly: fields={field_names!r}, columns={column_names!r}."
            )

    @property
    def covers_declared_object_measurement_domain(self) -> bool:
        """Return whether this payload already spans its declared object domain."""
        return False

    def column_values(self, column: str) -> ColumnValues:
        """Return one named column from this nominal columnar payload."""
        columns = self.columns
        if isinstance(columns, Mapping):
            return columns[column]
        return self[column]

    def column_value_segments(
        self, column: str
    ) -> Iterable[tuple[int, ColumnValues]]:
        """Read the current physical segments of one column in row order."""
        yield 0, self.column_values(column)

    def bounded_column_values(self, column: str, row_stop: int) -> ColumnValues:
        """Read a prefix without requiring whole-column admission."""
        return self.column_values(column)[:row_stop]

    def columnar_row_batches(
        self,
    ) -> Iterable[tuple[int, Mapping[str, ColumnValues]]]:
        """Read correlated column batches at the current payload epoch."""
        yield self.row_count(), {
            str(column): self.column_values(str(column)) for column in self.columns
        }

    def row_count(self) -> int:
        """Return the number of rows represented by this columnar payload."""
        columns = self.columns
        if not columns:
            return 0
        if isinstance(columns, Mapping):
            return len(next(iter(columns.values())))
        first_column = next(iter(columns))
        return len(self.column_values(first_column))

    def __len__(self) -> int:
        return self.row_count()

    def row_mappings(self) -> tuple[Mapping[str, object], ...]:
        """Return row-wise mappings for this columnar payload."""
        return tuple(self.iter_row_mappings())

    def iter_row_mappings(self) -> Iterable[Mapping[str, object]]:
        """Yield row-wise mappings for this columnar payload."""
        columns = tuple(str(column) for column in self.columns)
        column_values = tuple(self.column_values(column) for column in columns)
        for values in zip(*column_values, strict=True):
            yield dict(zip(columns, values, strict=True))

    def as_flat_columnar_rows(self) -> ColumnarRows:
        return self

    def for_row_batch_common_object_row_identity(self):
        """Handle row_batch presence for ColumnarRows.common_object_row_identity."""
        if self.object_row_identity is not None:
            yield self.object_row_identity

    def for_rows_object_identity_for_rows(self, label_payload, owner) -> MeasurementObjectRowIdentity:
        """Handle rows presence for CellProfilerObjectMeasurementRowPolicy.object_identity_for_rows."""
        if self.object_row_identity is not None:
            return self.object_row_identity
        return label_payload.measurement_object_row_identity(
            MeasurementObjectRowIdentity(type(owner).row_identity)
        )


class StoredColumnsMixin:
    """Expose a private ``_columns`` mapping through the ``columns`` property."""

    _columns: Mapping[str, ColumnValues]

    @property
    def columns(self) -> Mapping[str, ColumnValues]:
        return self._columns


class FieldsColumnarRows(ColumnarRows):
    """Shared fields override beneath ColumnarRows."""

    _fields: tuple[FieldSpec, ...]

    @property
    def fields(self) -> tuple[FieldSpec, ...]:
        return self._fields


class FieldsStoredColumnsRows(StoredColumnsMixin, FieldsColumnarRows):
    """Columnar rows backed by private ``_columns`` and ``_fields`` attributes."""


@dataclass(slots=True)
class FilteredColumnarRows(FieldsStoredColumnsRows):
    """Columnar rows filtered by one boolean row mask."""

    _fields: tuple[FieldSpec, ...]
    _columns: Mapping[str, ColumnValues]
    object_row_identity: MeasurementObjectRowIdentity | None = None

    def __post_init__(self) -> None:
        self.validate_fields()


def is_table_payload(data: object) -> bool:
    """Return whether data is a nominal schema-bearing table payload."""
    return isinstance(data, ColumnarRows)


def supports_measurement_row_mapping(row: object) -> bool:
    """Return whether ``measurement_row_mapping`` can project this row."""
    return isinstance(row, Mapping) or is_dataclass(row)


def measurement_row_mapping(row: object) -> Mapping[str, object]:
    """Return a mapping view for a supported measurement row payload."""
    if isinstance(row, Mapping):
        return row
    if is_dataclass(row):
        return asdict(row)
    raise TypeError(f"Unsupported measurement row type {type(row).__name__}.")


class MeasurementObjectRowIdentity(str, Enum):
    """How object-scoped measurement rows identify their measured object."""

    LABEL_ID = "label_id"
    ROW_ORDINAL = "row_ordinal"
    ROW_SEQUENCE = "row_sequence"

    @property
    def is_label_id(self) -> bool:
        return self is MeasurementObjectRowIdentity.LABEL_ID

    @property
    def is_row_ordinal(self) -> bool:
        return self is MeasurementObjectRowIdentity.ROW_ORDINAL


@dataclass(frozen=True, kw_only=True)
class DeclaredObjectMeasurementDomainFields:
    """Shared object-domain coverage flag and row identity on columnar measurement outputs."""

    __slots__ = ()
    declared_object_measurement_domain_covered: bool = False
    object_row_identity: MeasurementObjectRowIdentity | None = None


class TablePayloadShape(PayloadShape):
    name = "table"

    @classmethod
    def accepts(cls, value: object) -> bool:
        return is_table_payload(value)

    @classmethod
    def table_export_records(cls, records: tuple[RecordT, ...]) -> tuple[RecordT, ...]:
        """Every record declared with this table shape can own table exports."""
        return records
