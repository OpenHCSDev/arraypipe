from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from arraypipe.measurements.measurement_dialect import (
    EXECUTING_MEASUREMENT_DIALECT,
    MeasurementDialectLike,
    resolve_measurement_dialect,
)
from arraypipe.measurements.measurement_feature_queries import (
    ColumnarMeasurementTableSchema,
    MeasurementAxisValueProjection,
    MeasurementFeatureQuery,
    MeasurementFeatureValueIndex,
    MeasurementValueIndexResult,
)
from arraypipe.measurements.measurement_row_materialization import columnar_row_values
from arraypipe.measurements.runtime_measurements import (
    MeasurementRowAxisField,
    MeasurementTable,
    measurement_axis_integer_domain,
)

MeasurementTablesByObject = Mapping[str, tuple[MeasurementTable, ...]]


MeasurementValueIndexesByObject = Mapping[str, MeasurementValueIndexResult]


@dataclass(frozen=True)
class MeasurementObjectFeatureVectorBatchQuery:
    """Query multiple object-domain vectors for one measurement feature."""

    feature_name: str
    object_names: tuple[str, ...]
    dialect: MeasurementDialectLike = (
        EXECUTING_MEASUREMENT_DIALECT
    )

    def __post_init__(self) -> None:
        if not self.feature_name:
            raise ValueError(
                "MeasurementObjectFeatureVectorBatchQuery.feature_name cannot be empty."
            )
        if any(not name for name in self.normalized_object_names):
            raise ValueError(
                "MeasurementObjectFeatureVectorBatchQuery.object_names cannot contain "
                "empty names."
            )

    @property
    def normalized_object_names(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys(str(name) for name in self.object_names))

    @property
    def _feature_query(self) -> MeasurementFeatureQuery:
        return MeasurementFeatureQuery(
            self.feature_name,
            dialect=self.dialect,
        )

    def value_indexes(
        self,
        measurement_tables_by_object: MeasurementTablesByObject,
    ) -> MeasurementValueIndexesByObject:
        """Return current object-feature indexes from one correlated table pass."""
        object_names = self.normalized_object_names
        lookup = resolve_measurement_dialect(
            self.dialect
        ).feature_lookup(self.feature_name)
        query_objects_by_requested_object = {
            object_name: lookup.query_object_name(object_name)
            for object_name in object_names
        }
        indexes_by_object = self.empty_indexes(object_names)
        table_query = self._feature_query
        for table in self.feature_measurement_tables(measurement_tables_by_object):
            table_object_names = self.table_object_names(table, object_names)
            if not table_object_names:
                continue
            table_by_object = MeasurementFeatureValueIndex.from_columnar_table_by_object(
                table,
                table_query,
                {
                    object_name: query_objects_by_requested_object[object_name]
                    for object_name in table_object_names
                },
            )
            if table_by_object is not None:
                self.merge_indexes(
                    indexes_by_object,
                    {
                        object_name: index
                        for object_name, index in table_by_object.items()
                        if object_name is not None
                    },
                )
        resolved = {
            object_name: object_index.as_query_result()
            for object_name, object_index in indexes_by_object.items()
            if object_index.present
        }
        missing_object_names = tuple(
            object_name for object_name in object_names if object_name not in resolved
        )
        if missing_object_names:
            table_summaries = tuple(
                f"{object_name}:"
                + ";".join(
                    table_query.table_summaries(
                        measurement_tables_by_object[object_name]
                    )
                )
                for object_name in missing_object_names
            )
            raise ValueError(
                f"Could not resolve measurement feature {self.feature_name!r} "
                f"for object(s) {missing_object_names!r}; tables={table_summaries!r}."
            )
        return resolved

    def value_indexes_by_axis(
        self,
        measurement_tables_by_object: MeasurementTablesByObject,
        row_axis: MeasurementRowAxisField,
    ) -> dict[int, MeasurementValueIndexesByObject] | None:
        """Return current feature indexes preserving complete object/axis rows."""
        object_names = self.normalized_object_names
        lookup = resolve_measurement_dialect(
            self.dialect
        ).feature_lookup(self.feature_name)
        query_objects_by_requested_object = {
            object_name: lookup.query_object_name(object_name)
            for object_name in object_names
        }
        table_query = self._feature_query
        by_axis: dict[int, dict[str, MeasurementFeatureValueIndex]] = {}
        has_row_axis = False
        for table in self.feature_measurement_tables(measurement_tables_by_object):
            axis_values = self.table_axis_values(table, row_axis)
            if not axis_values:
                continue
            has_row_axis = True
            table_object_names = self.table_object_names(table, object_names)
            if not table_object_names:
                continue
            axis_column = columnar_row_values(table.rows, row_axis.value)
            _feature_name, table_indexes = next(
                ColumnarMeasurementTableSchema.from_table(table).feature_value_indexes(
                    table,
                    {table_query.feature_name: table_query},
                    {
                        table_query.feature_name: {
                            object_name: query_objects_by_requested_object[object_name]
                            for object_name in table_object_names
                        }
                    },
                    index_type=MeasurementFeatureValueIndex,
                    row_masks={
                        axis_value: MeasurementAxisValueProjection(
                            row_axis, axis_value
                        ).mask(axis_column)
                        for axis_value in axis_values
                    },
                )
            )
            for axis_value, indexes in table_indexes.items():
                if axis_value is None:
                    continue
                target = by_axis.setdefault(
                    axis_value, self.empty_indexes(object_names)
                )
                self.merge_indexes(
                    target,
                    {
                        object_name: index
                        for object_name, index in indexes.items()
                        if object_name is not None
                    },
                )
        if not has_row_axis:
            return None
        return {
            axis_value: {
                object_name: object_index.as_query_result()
                for object_name, object_index in indexes.items()
                if object_index.present
            }
            for axis_value, indexes in by_axis.items()
        }

    @staticmethod
    def empty_indexes(
        object_names: tuple[str, ...],
    ) -> dict[str, MeasurementFeatureValueIndex]:
        """Return empty mutable feature indexes keyed by object name."""
        return {
            object_name: MeasurementFeatureValueIndex() for object_name in object_names
        }

    @staticmethod
    def merge_indexes(
        target: dict[str, MeasurementFeatureValueIndex],
        source: Mapping[str, MeasurementFeatureValueIndex],
    ) -> None:
        """Merge object feature indexes in place."""
        for object_name, object_index in source.items():
            if object_name not in target:
                target[object_name] = MeasurementFeatureValueIndex()
            target[object_name] = target[object_name].merged(object_index)

    @staticmethod
    def table_axis_values(
        table: MeasurementTable,
        row_axis: MeasurementRowAxisField,
    ) -> tuple[int, ...]:
        """Return sorted declared values for one row axis on one table."""
        axis_field = row_axis.value
        rows = table.rows
        if axis_field not in {field.name for field in rows.fields}:
            return ()
        return measurement_axis_integer_domain(
            columnar_row_values(rows, axis_field),
            row_axis,
        )

    def table_object_names(
        self,
        table: MeasurementTable,
        requested_object_names: tuple[str, ...],
    ) -> tuple[str, ...]:
        """Return requested object domains represented by this table epoch."""
        semantics = ColumnarMeasurementTableSchema.from_table(table)
        if not semantics.object_names(table):
            return requested_object_names
        feature_lookup = resolve_measurement_dialect(
            self.dialect
        ).feature_lookup(self.feature_name)
        return tuple(
            object_name
            for object_name in requested_object_names
            if object_name in semantics.object_names(table)
            or feature_lookup.query_object_name(object_name) is None
        )

    def unique_measurement_tables(
        self,
        measurement_tables_by_object: MeasurementTablesByObject,
    ) -> tuple[MeasurementTable, ...]:
        """Return unique table owners across requested object domains."""
        tables: list[MeasurementTable] = []
        table_ids: set[int] = set()
        for object_name in self.normalized_object_names:
            for table in measurement_tables_by_object[object_name]:
                table_id = id(table)
                if table_id in table_ids:
                    continue
                table_ids.add(table_id)
                tables.append(table)
        return tuple(tables)

    def feature_measurement_tables(
        self,
        measurement_tables_by_object: MeasurementTablesByObject,
    ) -> tuple[MeasurementTable, ...]:
        """Return unique tables whose semantics can carry this feature."""
        query = self._feature_query
        return tuple(
            table
            for table in self.unique_measurement_tables(measurement_tables_by_object)
            if query.table_may_carry_feature(table)
        )
