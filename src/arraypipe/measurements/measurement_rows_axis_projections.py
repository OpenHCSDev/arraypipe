from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, is_dataclass, replace as dataclass_replace
from types import MappingProxyType
from typing import Any, cast

import numpy as np
from arraypipe.axes.axis_declarations import AxisFamily
from arraypipe.measurements.measurement_row_materialization import (
    MeasurementProjectedColumnarRows,
    MeasurementRowsAxisProjection,
    columnar_row_values,
    dataclass_init_field_names,
)
from arraypipe.measurements.measurement_row_values import (
    MEASUREMENT_SPARSE_CELL,
    is_structural_missing_measurement_cell,
)
from arraypipe.measurements.runtime_measurements import (
    MeasurementRowAxisField,
    measurement_axis_integer_domain,
    measurement_axis_integer_value,
)
from arraypipe.util.field_spec import FieldSpec
from arraypipe.payload.runtime_tabular_values import (
    ColumnarRows,
    StoredColumnsMixin,
    measurement_row_mapping,
)
from arraypipe.source.source_image_provenance import SourceImageProvenance
from arraypipe.dataset_sources.source_matching import source_component_metadata_value


def projected_columnar_fields(
    rows: ColumnarRows,
    field_spec: FieldSpec,
) -> tuple[FieldSpec, ...]:
    """Return fields for a projection that adds or replaces one exact column."""
    return FieldSpec.merge_exact(
        (rows.fields, (field_spec,)),
        context="projected column fields",
    )


class _ColumnNamesMappingMixin(Mapping[str, Sequence[Any]]):
    """Shared Mapping interface over a declared ``column_names`` tuple."""

    __slots__ = ()
    column_names: tuple[str, ...]

    def __contains__(self, column_name: object) -> bool:
        return column_name in self.column_names

    def __iter__(self):
        return iter(self.column_names)

    def __len__(self) -> int:
        return len(self.column_names)


@dataclass(frozen=True, slots=True)
class ColumnarRowColumnOverlay(_ColumnNamesMappingMixin):
    """Lazy column mapping that overlays projected columns on an existing table."""

    base_columns: Mapping[str, Sequence[Any]]
    overlay_columns: Mapping[str, Sequence[Any]]
    column_names: tuple[str, ...] = field(init=False)

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "column_names",
            tuple(
                dict.fromkeys(
                    (
                        *(str(column) for column in self.base_columns),
                        *(str(column) for column in self.overlay_columns),
                    )
                )
            ),
        )

    def __getitem__(self, column_name: str) -> Sequence[Any]:
        if column_name in self.overlay_columns:
            return self.overlay_columns[column_name]
        return self.base_columns[column_name]


@dataclass(frozen=True, slots=True)
class SequenceMeasurementRowsAxisProjection(MeasurementRowsAxisProjection):
    """Row-axis projection for row-sequence measurement payloads."""

    value_type = Sequence
    rows: Sequence[object]

    @property
    def has_rows(self) -> bool:
        return bool(self.rows)

    @property
    def row_count(self) -> int:
        return len(self.rows)

    @property
    def columns(self) -> Mapping[str, Sequence[Any]]:
        return MappingProxyType({})

    def declares_axis_field(self, axis: MeasurementRowAxisField) -> bool:
        return any(axis.value in measurement_row_mapping(row) for row in self.rows)

    def has_axisless_rows(self, axis: MeasurementRowAxisField) -> bool:
        return any(
            measurement_axis_integer_value(
                measurement_row_mapping(row).get(axis.value),
                axis,
            )
            is None
            for row in self.rows
        )

    @staticmethod
    def _with_slice_index(
        row: object,
        row_mapping: Mapping[str, object],
        slice_index_field: str,
        slice_index: int,
    ) -> object:
        if is_dataclass(row):
            if (
                slice_index_field in row_mapping
                and slice_index_field in dataclass_init_field_names(type(row))
            ):
                return dataclass_replace(cast(Any, row), **{slice_index_field: slice_index})
        projected_row = dict(row_mapping)
        projected_row[slice_index_field] = slice_index
        return projected_row

    def project_runtime_slice_index(
        self,
        slice_index: int,
    ) -> Sequence[object]:
        """Stamp runtime-slice index while preserving row dataclass types."""
        slice_index_field = MeasurementRowAxisField.SLICE_INDEX.value
        projected_index = int(slice_index)
        return [
            self._with_slice_index(
                row,
                measurement_row_mapping(row),
                slice_index_field,
                projected_index,
            )
            for row in self.rows
        ]

    def remap_runtime_slice_indices(
        self,
        values: Mapping[int, int],
        *,
        axisless_value: int | None = None,
    ) -> Sequence[object]:
        slice_index_field = MeasurementRowAxisField.SLICE_INDEX.value
        projected_rows: list[object] = []
        for row in self.rows:
            row_mapping = measurement_row_mapping(row)
            slice_index = measurement_axis_integer_value(
                row_mapping.get(slice_index_field),
                MeasurementRowAxisField.SLICE_INDEX,
            )
            if slice_index is None:
                if axisless_value is None:
                    projected_rows.append(row)
                    continue
                projected_row = dict(row_mapping)
                projected_row[slice_index_field] = int(axisless_value)
                projected_rows.append(projected_row)
                continue
            if slice_index not in values:
                raise ValueError(
                    "Measurement row runtime-slice remapping has no value for "
                    f"slice_index={slice_index}."
                )
            projected_rows.append(
                self._with_slice_index(
                    row,
                    row_mapping,
                    slice_index_field,
                    int(values[slice_index]),
                )
            )
        return projected_rows

    def present_axis_values(self, field_name: str) -> tuple[int, ...]:
        """Return present integer axis values for one measurement row field."""
        axis = MeasurementRowAxisField(field_name)
        return tuple(
            dict.fromkeys(
                integer_value
                for row in (measurement_row_mapping(row) for row in self.rows)
                for integer_value in (
                    measurement_axis_integer_value(row.get(field_name), axis),
                )
                if integer_value is not None
            )
        )


@dataclass(frozen=True, slots=True)
class ColumnarMeasurementRowsAxisProjection(
    StoredColumnsMixin,
    MeasurementRowsAxisProjection,
):
    """Row-axis projection for nominal columnar measurement payloads."""

    value_type = ColumnarRows
    rows: ColumnarRows
    _columns: Mapping[str, Sequence[Any]] = field(
        init=False,
        repr=False,
        compare=False,
    )

    def __post_init__(self) -> None:
        columns = self.rows.columns
        if isinstance(columns, Mapping) and all(
            isinstance(column, str) for column in columns
        ):
            object.__setattr__(self, "_columns", columns)
            return
        object.__setattr__(
            self,
            "_columns",
            MappingProxyType(
                {
                    str(column): columnar_row_values(self.rows, str(column))
                    for column in self.rows.columns
                }
            ),
        )

    @property
    def has_rows(self) -> bool:
        return self.rows.row_count() > 0

    @property
    def row_count(self) -> int:
        return self.rows.row_count()

    def declares_axis_field(self, axis: MeasurementRowAxisField) -> bool:
        return axis.value in self.columns

    @staticmethod
    def _integer_column(values: Sequence[object]) -> np.ndarray | None:
        """Admit a numeric integer vector without retaining mutable source state."""
        column = np.asarray(values)
        return column if column.ndim == 1 and column.dtype.kind in "biu" else None

    def has_axisless_rows(self, axis: MeasurementRowAxisField) -> bool:
        values = self.columns.get(axis.value)
        if values is None:
            return self.has_rows
        if self._integer_column(values) is not None:
            return False
        return any(
            measurement_axis_integer_value(value, axis) is None for value in values
        )

    def present_axis_values(self, field_name: str) -> tuple[int, ...]:
        """Return present integer axis values in their source encounter order."""
        values = self.columns.get(field_name, ())
        integers = self._integer_column(values)
        if integers is not None:
            domain, first_positions = np.unique(integers, return_index=True)
            return tuple(int(value) for value in domain[np.argsort(first_positions)])
        return measurement_axis_integer_domain(
            values, MeasurementRowAxisField(field_name)
        )

    def project_runtime_slice_index(
        self,
        slice_index: int,
    ) -> ColumnarRows:
        slice_index_field = MeasurementRowAxisField.SLICE_INDEX.value
        return MeasurementProjectedColumnarRows(
            ColumnarRowColumnOverlay(
                self.columns,
                MappingProxyType(
                    {slice_index_field: (int(slice_index),) * self.rows.row_count()}
                ),
            ),
            fields=projected_columnar_fields(
                self.rows,
                FieldSpec(slice_index_field, int),
            ),
            declared_object_measurement_domain_covered=(
                self.rows.covers_declared_object_measurement_domain
            ),
            object_row_identity=self.rows.object_row_identity,
        )

    def remap_runtime_slice_indices(
        self,
        values: Mapping[int, int],
        *,
        axisless_value: int | None = None,
    ) -> ColumnarRows:
        slice_index_field = MeasurementRowAxisField.SLICE_INDEX.value
        if slice_index_field not in self.columns:
            if axisless_value is None:
                return self.rows
            return self.project_runtime_slice_index(axisless_value)
        source_values = self.columns[slice_index_field]
        integers = self._integer_column(source_values)
        if integers is not None:
            domain, inverse = np.unique(integers, return_inverse=True)
            remapped = []
            for value in domain:
                slice_index = int(value)
                if slice_index not in values:
                    raise ValueError(
                        "Measurement row runtime-slice remapping has no value for "
                        f"slice_index={slice_index!r}."
                    )
                remapped.append(int(values[slice_index]))
            integer_bounds = np.iinfo(np.int64)
            dtype = (
                np.int64
                if all(
                    integer_bounds.min <= value <= integer_bounds.max
                    for value in remapped
                )
                else object
            )
            projected_values: Sequence[Any] = cast(
                Sequence[Any],
                np.asarray(remapped, dtype=dtype)[inverse],
            )
        else:
            remapped_column: list[Any] = []
            for value in self.columns[slice_index_field]:
                if is_structural_missing_measurement_cell(value):
                    remapped_column.append(
                        value if axisless_value is None else int(axisless_value)
                    )
                    continue
                row_slice_index = measurement_axis_integer_value(
                    value,
                    MeasurementRowAxisField.SLICE_INDEX,
                )
                if row_slice_index is None:
                    if axisless_value is None:
                        remapped_column.append(value)
                        continue
                    remapped_column.append(int(axisless_value))
                    continue
                if row_slice_index not in values:
                    raise ValueError(
                        "Measurement row runtime-slice remapping has no value for "
                        f"slice_index={row_slice_index!r}."
                    )
                remapped_column.append(int(values[row_slice_index]))
            projected_values = remapped_column
        return MeasurementProjectedColumnarRows(
            ColumnarRowColumnOverlay(
                self.columns,
                MappingProxyType({slice_index_field: projected_values}),
            ),
            fields=projected_columnar_fields(
                self.rows,
                FieldSpec(slice_index_field, int),
            ),
            declared_object_measurement_domain_covered=(
                self.rows.covers_declared_object_measurement_domain
            ),
            object_row_identity=self.rows.object_row_identity,
        )


def measurement_rows_with_source_provenance(
    rows: ColumnarRows,
    provenance: SourceImageProvenance,
) -> ColumnarRows:
    """Attach exact source coordinates to measurement rows.

    Runtime-plane provenance owns biological coordinates. Rows carrying the
    canonical ``slice_index`` receive the matching plane's coordinates; axisless
    rows receive only values common to the complete represented stack. Existing
    producer-declared biological coordinate columns require exact consistency.
    Producer-declared source-image ownership is retained, with runtime provenance
    filling only missing source-image values.
    """

    row_count = rows.row_count()
    if row_count == 0 or not provenance.has_values:
        return rows

    projection = MeasurementRowsAxisProjection.from_rows(rows)
    if not isinstance(projection, ColumnarMeasurementRowsAxisProjection):
        raise TypeError(
            "Measurement source-provenance projection requires schema-bearing "
            "ColumnarRows."
        )
    source_provenance = provenance.with_common_scalar_identity_from_planes()
    slice_field = MeasurementRowAxisField.SLICE_INDEX.value
    slice_values = projection.columns.get(slice_field)
    coordinate_columns: dict[str, tuple[object, ...]] = {}

    def metadata_for_row(row_index: int):
        if slice_values is None:
            return source_provenance.source_component_metadata
        slice_index = measurement_axis_integer_value(
            slice_values[row_index],
            MeasurementRowAxisField.SLICE_INDEX,
        )
        if slice_index is None:
            return source_provenance.source_component_metadata
        if slice_index < 0 or (
            source_provenance.source_plane_count
            and slice_index >= source_provenance.source_plane_count
        ):
            raise ValueError(
                "Measurement row source coordinate projection has "
                f"slice_index={slice_index}, but provenance declares "
                f"{source_provenance.source_plane_count} runtime plane(s)."
            )
        return source_provenance.component_metadata_for_plane(slice_index)

    metadata_by_row = tuple(metadata_for_row(index) for index in range(row_count))
    for component in AxisFamily.active().axes:
        values = tuple(
            (
                MEASUREMENT_SPARSE_CELL
                if (
                    value := source_component_metadata_value(
                        metadata_by_row[row_index] or {},
                        component,
                    )
                )
                is None
                else value
            )
            for row_index in range(row_count)
        )
        if not all(is_structural_missing_measurement_cell(value) for value in values):
            coordinate_columns[component.name] = values


    def source_names_for_row(row_index: int) -> tuple[str, ...]:
        if slice_values is None:
            return source_provenance.represented_source_image_names
        slice_index = measurement_axis_integer_value(
            slice_values[row_index],
            MeasurementRowAxisField.SLICE_INDEX,
        )
        if slice_index is None:
            return source_provenance.represented_source_image_names
        return source_provenance.source_image_names_for_plane(slice_index)

    overlay_columns: dict[str, Sequence[object]] = {}
    added_fields: list[FieldSpec] = []
    for field_name, projected_values in coordinate_columns.items():
        existing_values = projection.columns.get(field_name)
        if existing_values is None:
            overlay_columns[field_name] = projected_values
            added_fields.append(FieldSpec(field_name, str, required=False))
            continue
        reconciled_values: list[object] = []
        for row_index, (existing, projected) in enumerate(
            zip(existing_values, projected_values, strict=True)
        ):
            if existing is None or is_structural_missing_measurement_cell(existing):
                reconciled_values.append(projected)
                continue
            if is_structural_missing_measurement_cell(projected):
                reconciled_values.append(existing)
                continue
            if str(existing) != str(projected):
                raise ValueError(
                    "Measurement row source coordinate conflicts with runtime "
                    f"provenance for field {field_name!r}, row {row_index}: "
                    f"{existing!r} != {projected!r}."
                )
            reconciled_values.append(existing)
        overlay_columns[field_name] = tuple(reconciled_values)

    source_names = tuple(
        MEASUREMENT_SPARSE_CELL if len(names) != 1 else names[0]
        for row_index in range(row_count)
        for names in (source_names_for_row(row_index),)
    )
    if not all(is_structural_missing_measurement_cell(value) for value in source_names):
        source_field = MeasurementRowAxisField.SOURCE_IMAGE_NAME.value
        existing_source_names = projection.columns.get(source_field)
        if existing_source_names is None:
            overlay_columns[source_field] = source_names
            added_fields.append(FieldSpec(source_field, str, required=False))
        else:
            overlay_columns[source_field] = tuple(
                (
                    projected
                    if existing is None
                    or is_structural_missing_measurement_cell(existing)
                    else existing
                )
                for existing, projected in zip(
                    existing_source_names,
                    source_names,
                    strict=True,
                )
            )

    if not overlay_columns:
        return rows

    return MeasurementProjectedColumnarRows(
        ColumnarRowColumnOverlay(
            projection.columns,
            MappingProxyType(overlay_columns),
        ),
        fields=FieldSpec.merge_exact(
            (rows.fields, tuple(added_fields)),
            context="source-provenance-qualified measurement fields",
        ),
        declared_object_measurement_domain_covered=(
            rows.covers_declared_object_measurement_domain
        ),
        object_row_identity=rows.object_row_identity,
    )
