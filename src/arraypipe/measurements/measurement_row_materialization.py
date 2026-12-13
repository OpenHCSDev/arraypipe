"""Measurement row materialization and columnar view semantics."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import (
    Iterable,
    Iterator,
    Mapping,
    Sequence,
)
from dataclasses import KW_ONLY, dataclass, field, fields as dataclass_fields, is_dataclass
from functools import lru_cache
from types import MappingProxyType
from typing import Any, ClassVar, cast

from arraypipe.axes.alias_property import AliasProperty
from arraypipe.measurements.measurement_row_values import is_structural_missing_measurement_cell
from arraypipe.measurements.runtime_measurements import (
    MeasurementRowAxisField,
    MeasurementRowValueField,
    MeasurementTable,
    measurement_axis_integer_domain,
)
from arraypipe.payload.field_spec import FieldSpec
from arraypipe.payload.runtime_plane_projection import RuntimePlaneAxisValueProjection
from arraypipe.payload.runtime_tabular_values import (
    ColumnarRows,
    MeasurementObjectRowIdentity,
    measurement_row_mapping,
)
from metaclass_registry import AutoRegisterMeta
import numpy as np

from metaclass_registry.strategies import NominalTypeStrategyFamilyMixin

from enum import Enum


def columnar_row_values(rows: ColumnarRows, column: str) -> Sequence[object]:
    """Return one column from a nominal columnar payload."""
    return rows.column_values(column)


def iter_measurement_rows(
    measurement_tables: Iterable[MeasurementTable],
) -> Iterator[object]:
    """Yield row payloads from measurement tables without materializing them."""
    for table in measurement_tables:
        yield from table.rows.iter_row_mappings()


def measurement_rows(
    measurement_tables: tuple[MeasurementTable, ...],
) -> tuple[object, ...]:
    """Flatten row payloads from measurement tables."""
    return tuple(iter_measurement_rows(measurement_tables))


def measurement_table_axis_values(
    table: MeasurementTable,
    axis: MeasurementRowAxisField,
) -> set[int]:
    """Return declared row-axis values for one measurement table."""
    axis_field = axis.value
    column_names = tuple(str(column) for column in table.rows.columns)
    if axis_field not in column_names:
        return set()
    return set(
        measurement_axis_integer_domain(
            columnar_row_values(table.rows, axis_field),
            axis,
        )
    )


class RuntimeSliceProjectedMeasurementColumnarRows(ColumnarRows):
    """Columnar measurement rows projected along a declared runtime-slice axis."""

    __slots__ = ()

    def value_for_slice(self, context: RuntimePlaneAxisValueProjection) -> Any:
        if context.axis.one_plane_per_runtime_slice:
            return MeasurementRowsAxisProjection.from_rows(
                self
            ).project_runtime_slice_index(context.require_plane_index())
        return self


@dataclass(frozen=True, slots=True)
class DeclaredObjectMeasurementDomainFlagColumnarRows(ColumnarRows):
    """Columnar measurement rows declaring object-domain coverage via a boolean field."""

    columns: Mapping[str, Sequence[Any]]
    _: KW_ONLY
    fields: tuple[FieldSpec, ...] = ()
    declared_object_measurement_domain_covered: bool = False
    object_row_identity: MeasurementObjectRowIdentity | None = None

    def __post_init__(self) -> None:
        self.validate_fields()

    def __iter__(self):
        yield from self.iter_row_mappings()

    @property
    def covers_declared_object_measurement_domain(self) -> bool:
        """Return whether these rows span their declared object domain."""
        return bool(self.declared_object_measurement_domain_covered)


class DirectColumnMappingRowsMixin(ColumnarRows):
    """Columnar measurement rows yielding row mappings directly from ``_columns``."""

    def iter_row_mappings(self):
        columns = self._columns
        for row_index in range(len(self)):
            yield {
                field_name: values[row_index] for field_name, values in columns.items()
            }


class ObjectMeasurementColumnarRows(RuntimeSliceProjectedMeasurementColumnarRows):
    """Object measurement columns spanning their declared label domain."""

    @property
    def covers_declared_object_measurement_domain(self) -> bool:
        """Object-measurement carriers span their declared label domain."""
        return True

    def __iter__(self):
        yield from self.iter_row_mappings()


@dataclass(frozen=True, slots=True)
class MeasurementProjectedColumnarRows(
    RuntimeSliceProjectedMeasurementColumnarRows,
    DeclaredObjectMeasurementDomainFlagColumnarRows,
):
    """Columnar measurement rows with projected row-axis values."""

    @classmethod
    def from_columnar_rows(
        cls,
        rows: ColumnarRows,
        *,
        row_indices: Sequence[int] | None = None,
        declared_object_measurement_domain_covered: bool,
        object_row_identity: MeasurementObjectRowIdentity | None,
    ) -> MeasurementProjectedColumnarRows:
        """Project declared columns without reconstructing row mappings."""
        fields = rows.fields
        if row_indices is None:
            columns = {
                field_spec.name: rows.column_values(field_spec.name)
                for field_spec in fields
            }
        else:
            selected_indices = tuple(int(row_index) for row_index in row_indices)
            row_count = rows.row_count()
            invalid_indices = tuple(
                row_index
                for row_index in selected_indices
                if row_index < 0 or row_index >= row_count
            )
            if invalid_indices:
                raise IndexError(
                    "Columnar row projection indices are outside the row domain: "
                    f"{invalid_indices!r} for {row_count} rows."
                )
            numpy_indices = np.asarray(selected_indices, dtype=np.intp)

            def selected_values(field_spec: FieldSpec) -> Sequence[Any]:
                values = rows.column_values(field_spec.name)
                if isinstance(values, np.ndarray):
                    return values[numpy_indices]
                return tuple(values[row_index] for row_index in selected_indices)

            columns = {
                field_spec.name: selected_values(field_spec) for field_spec in fields
            }
        return cls(
            MappingProxyType(columns),
            fields=fields,
            declared_object_measurement_domain_covered=(
                declared_object_measurement_domain_covered
            ),
            object_row_identity=object_row_identity,
        )

    def __getitem__(
        self, row_index: int | slice
    ) -> Mapping[str, object] | tuple[Mapping[str, object], ...]:
        if not isinstance(row_index, (int, slice)):
            raise TypeError(
                f"{type(self).__name__} indices must be integers or slices, got "
                f"{type(row_index).__name__}."
            )
        if isinstance(row_index, slice):
            return tuple(
                self._row_mapping_at(selected_index)
                for selected_index in range(*row_index.indices(len(self)))
            )
        selected_index = row_index if row_index >= 0 else len(self) + row_index
        if selected_index < 0 or selected_index >= len(self):
            raise IndexError(row_index)
        return self._row_mapping_at(selected_index)

    def _row_mapping_at(self, row_index: int) -> Mapping[str, object]:
        return {
            field_name: value
            for field_name, values in self.columns.items()
            for value in (values[row_index],)
            if not is_structural_missing_measurement_cell(value)
        }

    def iter_row_mappings(self):
        columns = tuple(str(column) for column in self.columns)
        column_values = tuple(self.column_values(column) for column in columns)
        for row_index in range(len(self)):
            yield {
                field_name: values[row_index]
                for field_name, values in zip(columns, column_values, strict=True)
                if not is_structural_missing_measurement_cell(values[row_index])
            }


class MeasurementRowsAxisProjection(
    NominalTypeStrategyFamilyMixin,
    ABC,
    metaclass=AutoRegisterMeta,
):
    """Project measurement rows along the OpenHCS runtime slice axis."""

    @classmethod
    def from_rows(
        cls,
        rows: Sequence[object] | ColumnarRows,
    ) -> MeasurementRowsAxisProjection:
        projection_type = cls.strategy_types_for_nominal_value(rows)[0]
        return cast(MeasurementRowsAxisProjection, projection_type(rows=rows))

    @staticmethod
    def row_has_axis(row: Mapping[str, object]) -> bool:
        return MeasurementRowAxisField.SLICE_INDEX.value in row

    @property
    @abstractmethod
    def has_rows(self) -> bool:
        """Return whether this projection has row payloads to project."""

    @property
    @abstractmethod
    def row_count(self) -> int:
        """Return the number of measurement rows represented by this projection."""

    @property
    @abstractmethod
    def columns(self) -> Mapping[str, Sequence[Any]]:
        """Return column vectors when the underlying rows are columnar."""

    @abstractmethod
    def declares_axis_field(self, axis: MeasurementRowAxisField) -> bool:
        """Return whether the row representation declares ``axis``."""

    @abstractmethod
    def has_axisless_rows(self, axis: MeasurementRowAxisField) -> bool:
        """Return whether any represented row omits an exact ``axis`` value."""

    @property
    def has_axis(self) -> bool:
        """Return whether rows declare the runtime slice coordinate."""
        return self.declares_axis_field(MeasurementRowAxisField.SLICE_INDEX)

    @abstractmethod
    def present_axis_values(self, field_name: str) -> tuple[int, ...]:
        """Return present integer value domain for one measurement row-axis field."""

    @abstractmethod
    def project_runtime_slice_index(
        self,
        slice_index: int,
    ) -> Sequence[object] | ColumnarRows:
        """Return rows stamped into one runtime slice."""

    @abstractmethod
    def remap_runtime_slice_indices(
        self,
        values: Mapping[int, int],
        *,
        axisless_value: int | None = None,
    ) -> Sequence[object] | ColumnarRows:
        """Return rows with declared runtime-slice values remapped exactly."""


def dataclass_init_field_names(row_type: type[object]) -> frozenset[str]:
    """Return constructor-backed dataclass field names for row replacement."""
    return frozenset(field.name for field in dataclass_fields(row_type) if field.init)


@dataclass(slots=True)
class MeasurementColumnarRowsView(ColumnarRows):
    """Base for columnar measurement views that derive columns from another table."""

    _columns: Mapping[str, Sequence[object]] = field(
        init=False,
        repr=False,
        compare=False,
    )
    _fields: tuple[FieldSpec, ...] = field(
        init=False,
        repr=False,
        compare=False,
    )
    object_row_identity: MeasurementObjectRowIdentity | None = field(
        default=None,
        init=False,
    )

    columns: ClassVar[AliasProperty[Mapping[str, Sequence[object]]]] = AliasProperty(
        "_columns"
    )
    fields: ClassVar[AliasProperty[tuple[FieldSpec, ...]]] = AliasProperty("_fields")

    def iter_row_mappings(self) -> Iterator[Mapping[str, object]]:
        columns = tuple(str(column) for column in self.columns)
        column_values = tuple(self.column_values(column) for column in columns)
        for values in zip(*column_values, strict=True):
            yield {
                column: value
                for column, value in zip(columns, values, strict=True)
                if not is_structural_missing_measurement_cell(value)
            }


@dataclass(slots=True)
class DataclassMeasurementColumnarRows(
    RuntimeSliceProjectedMeasurementColumnarRows,
    DirectColumnMappingRowsMixin,
):
    """Columnar view over homogeneous dataclass measurement rows."""

    rows: Sequence[object]
    row_type: type[object] | None = None
    _columns: Mapping[str, Sequence[object]] = field(
        init=False,
        repr=False,
        compare=False,
    )
    columns: ClassVar[AliasProperty[Mapping[str, Sequence[object]]]] = AliasProperty(
        "_columns"
    )
    _fields: tuple[FieldSpec, ...] = field(
        init=False,
        repr=False,
        compare=False,
    )
    fields: ClassVar[AliasProperty[tuple[FieldSpec, ...]]] = AliasProperty("_fields")

    def __post_init__(self) -> None:
        row_type = self.row_type
        if row_type is None:
            if not self.rows:
                raise TypeError(
                    "DataclassMeasurementColumnarRows requires row_type for zero rows."
                )
            row_type = type(self.rows[0])
        if not is_dataclass(row_type):
            raise TypeError(
                "DataclassMeasurementColumnarRows requires dataclass rows, "
                f"got {row_type.__name__}."
            )
        if not all(type(row) is row_type for row in self.rows):
            raise TypeError(
                "DataclassMeasurementColumnarRows requires homogeneous row types."
            )
        self.row_type = row_type
        self._fields = FieldSpec.from_dataclass_type(row_type)
        column_names = tuple(field_spec.name for field_spec in self._fields)
        row_mappings = tuple(measurement_row_mapping(row) for row in self.rows)
        self._columns = {
            column_name: tuple(row[column_name] for row in row_mappings)
            for column_name in column_names
        }
        self.validate_fields()

    def __len__(self) -> int:
        return len(self.rows)

    def __iter__(self):
        yield from self.iter_row_mappings()


class MeasurementTableRowLayout(str, Enum):
    """Nominal row layout for measurement tables."""

    LONG = "long"
    WIDE = "wide"


def measurement_table_row_layout_from_fields(
    fields: Iterable[FieldSpec],
) -> MeasurementTableRowLayout | None:
    """Return row layout declared by table fields when fields are authoritative."""
    return _measurement_table_row_layout_from_field_names(
        tuple((field.name for field in fields))
    )


@lru_cache(maxsize=256)
def _measurement_table_row_layout_from_field_names(
    field_names_tuple: tuple[str, ...],
) -> MeasurementTableRowLayout | None:
    """Return row layout declared by field names."""
    field_names = frozenset(field_names_tuple)
    if not field_names:
        return None
    has_feature_field = bool(
        field_names & MeasurementRowAxisField.feature_name_field_names()
    )
    has_value_field = bool(field_names & MeasurementRowValueField.field_names())
    if has_feature_field and (not has_value_field):
        raise ValueError(
            f"Long-form measurement table fields must declare both a feature field and a value field, got fields {sorted(field_names)!r}."
        )
    return (
        MeasurementTableRowLayout.LONG
        if has_feature_field
        else MeasurementTableRowLayout.WIDE
    )


