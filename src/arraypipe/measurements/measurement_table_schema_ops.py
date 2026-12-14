"""Row-masking and feature-value indexing operations for ColumnarMeasurementTableSchema."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Iterator, Mapping, Sequence
from typing import Any

import numpy as np

from arraypipe.measurements.measurement_row_materialization import columnar_row_values
from arraypipe.measurements.measurement_row_values import (
    is_structural_missing_measurement_cell as _is_structural_missing_measurement_cell,
    measurement_object_label_value,
)
from arraypipe.measurements.runtime_measurements import (
    MeasurementRowAxisField,
    MeasurementScalarLiteral,
    MeasurementTable,
)
from arraypipe.payload.runtime_identifier import normalize_runtime_identifier
from arraypipe.payload.runtime_tabular_values import ColumnarRows


class ColumnarMeasurementTableSchemaOpsMixin(ABC):
    """Subject, object-mask, and feature-value indexing ops for columnar measurement schemas."""

    table: MeasurementTable
    columns: tuple[str, ...]
    normalized_columns: dict[str, str]
    feature_name_values: Sequence[object] | None
    object_name_values: Sequence[object] | None
    source_image_name_values: Sequence[object] | None
    feature_masks_by_candidates: dict[tuple[str, ...], Any]
    object_masks_by_name: dict[str, Any]
    source_masks_by_candidates: dict[tuple[str, ...], Any]

    @abstractmethod
    def feature_mask(self, candidates: tuple[str, ...]) -> Any | None: ...

    @abstractmethod
    def feature_masks(
        self, candidates: Sequence[tuple[str, ...]]
    ) -> Mapping[tuple[str, ...], Any]: ...

    @abstractmethod
    def source_mask(self, source_candidates: tuple[str, ...]) -> Any | None: ...

    @abstractmethod
    def matching_feature_column(self, query: Any) -> str | None: ...

    @abstractmethod
    def default_object_id_field(self) -> str | None: ...

    def object_names(self) -> tuple[str, ...]:
        """Derive current subjects from table ownership and admitted row columns."""
        return self.table.subject.for_subject_object_names(self)

    def distinct_object_names(self) -> tuple[str, ...]:
        """Return deduplicated non-empty object names from row values, if present."""
        if self.object_name_values is None:
            return ()
        return tuple(
            dict.fromkeys(
                name
                for value in self.object_name_values
                for name in (str(value).strip(),)
                if name
            )
        )

    def feature_names(self) -> frozenset[str]:
        """Derive current declared features without a parallel semantics carrier."""
        if self.feature_name_values is not None:
            return frozenset(
                str(value)
                for value in self.feature_name_values
                if value not in (None, "")
            )
        excluded = set(MeasurementRowAxisField.field_names())
        self.table.subject.for_subject_feature_names(excluded)
        return frozenset(name for name in self.columns if name not in excluded)

    @staticmethod
    def _feature_name_values(
        rows: ColumnarRows,
        columns: tuple[str, ...],
    ) -> Sequence[object] | None:
        for field_name in MeasurementRowAxisField.feature_name_field_names():
            if field_name in columns:
                return columnar_row_values(rows, field_name)
        return None

    def object_mask(self, object_name: str) -> Any | None:
        """Return a boolean row mask for a row-owned object table."""
        if self.object_name_values is None:
            return None
        cached = self.object_masks_by_name.get(object_name)
        if cached is not None:
            return cached

        normalized_object_name = normalize_runtime_identifier(object_name)
        normalized_objects = np.asarray(
            [normalize_runtime_identifier(value) for value in self.object_name_values],
            dtype=object,
        )
        mask = normalized_objects == normalized_object_name
        self.object_masks_by_name[object_name] = mask
        return mask

    def feature_value_indexes(
        self,
        queries: Mapping[str, Any],
        query_object_names_by_feature: Mapping[str, Mapping[str | None, str | None]],
        *,
        index_type: type[Any],
        row_masks: Mapping[int | None, Any | None] | None = None,
        measurement_value_qualifier: Callable[[object], bool] | None = None,
    ) -> Iterator[tuple[str, dict[int | None, dict[str | None, Any]]]]:
        """Project one admitted table epoch into feature/object/axis indexes.

        Default qualification is shared per physical column. Opaque qualifiers
        run for each query before reading its object identity, preserving their
        observable calls and mutations. Nothing survives this call.
        """
        table = self.table
        rows = table.rows
        projections: Mapping[int | None, Any | None] = (
            {None: None} if row_masks is None else row_masks
        )
        object_labels_by_row: dict[int, int | None] = {}
        admitted_columns: dict[str, tuple[Any, Any]] = {}
        columns_by_token: dict[str, list[str]] = {}
        for column, token in self.normalized_columns.items():
            columns_by_token.setdefault(token, []).append(column)
        self.feature_masks(tuple(query.field_candidates for query in queries.values()))
        for feature_name, query in queries.items():
            if measurement_value_qualifier is not None:
                admitted_columns.clear()
                object_labels_by_row.clear()
            query_object_names_by_result = query_object_names_by_feature[feature_name]
            if not query.table_source_matches_feature(table):
                yield feature_name, {
                    axis: {
                        result_name: index_type()
                        for result_name in query_object_names_by_result
                    }
                    for axis in projections
                }
                continue
            if self.feature_name_values is None:
                feature_columns = tuple(
                    dict.fromkeys(
                        column
                        for candidate in query.field_candidates
                        for column in columns_by_token.get(candidate, ())
                    )
                )
            else:
                feature_column = self.matching_feature_column(query)
                feature_columns = () if feature_column is None else (feature_column,)
            if not feature_columns:
                yield feature_name, {axis: {} for axis in projections}
                continue
            raw_values: Any = None
            value_mask: Any = None
            for feature_column in feature_columns:
                if feature_column not in admitted_columns:
                    values = np.asarray(
                        columnar_row_values(rows, feature_column), dtype=object
                    )
                    mask = np.asarray(
                        [
                            not _is_structural_missing_measurement_cell(value)
                            and (
                                bool(measurement_value_qualifier(value))
                                if measurement_value_qualifier is not None
                                else MeasurementScalarLiteral(
                                    value
                                ).is_present_measurement_value
                            )
                            for value in values
                        ],
                        dtype=bool,
                    )
                    admitted_columns[feature_column] = values, mask
                candidate_values, candidate_mask = admitted_columns[feature_column]
                if raw_values is None:
                    raw_values, value_mask = candidate_values, candidate_mask
                    continue
                selected_mask = np.logical_and(
                    np.logical_not(value_mask), candidate_mask
                )
                # Alias precedence selects the first present value per row.
                raw_values = np.where(selected_mask, candidate_values, raw_values)
                value_mask = np.logical_or(value_mask, candidate_mask)
            row_indices = np.flatnonzero(value_mask)
            yield feature_name, self._project_feature_indexes(
                query,
                row_indices,
                raw_values[row_indices],
                projections,
                query_object_names_by_result,
                index_type,
                object_labels_by_row,
            )

    def _project_feature_indexes(
        self,
        query: Any,
        row_indices: Any,
        values: Any,
        projections: Mapping[int | None, Any | None],
        query_object_names: Mapping[str | None, str | None],
        index_type: type[Any],
        object_labels_by_row: dict[int, int | None],
    ) -> dict[int | None, dict[str | None, Any]]:
        table = self.table
        source_mask = self.source_mask(query.source_candidates)
        feature_mask = self.feature_mask(query.field_candidates)
        mask = np.ones(len(row_indices), dtype=bool)
        if source_mask is not None:
            mask &= source_mask[row_indices]
        if feature_mask is not None:
            mask &= feature_mask[row_indices]
        row_indices, values = row_indices[mask], values[mask]
        object_id_field = (
            table.subject.object_id_field_in(self.columns)
            or self.default_object_id_field()
        )
        object_ids = (
            None
            if object_id_field is None
            else columnar_row_values(table.rows, object_id_field)
        )
        by_axis = {}
        for axis, row_mask in projections.items():
            projected_mask = (
                np.ones(len(row_indices), dtype=bool)
                if row_mask is None
                else row_mask[row_indices]
            )
            indexes = {}
            for result_name, object_name in query_object_names.items():
                object_mask = None
                if object_name is not None:
                    matched, object_mask = table.subject.resolve_query_object_mask(
                        object_name,
                        has_row_object_names=self.object_name_values is not None,
                        mask_for_object=self.object_mask,
                    )
                    if not matched:
                        continue
                effective_mask = (
                    projected_mask
                    if object_mask is None
                    else np.logical_and(projected_mask, object_mask[row_indices])
                )
                object_values = values[effective_mask].astype(float, copy=False)
                if object_ids is None:
                    indexes[result_name] = index_type(
                        {}, [float(value) for value in object_values]
                    )
                    continue
                values_by_label = {}
                for row_index, value in zip(
                    row_indices[effective_mask], object_values, strict=True
                ):
                    if row_index not in object_labels_by_row:
                        object_labels_by_row[row_index] = measurement_object_label_value(
                            object_ids[row_index]
                        )
                    object_label = object_labels_by_row[row_index]
                    if object_label is not None:
                        values_by_label[object_label] = float(value)
                indexes[result_name] = index_type(values_by_label, [])
            by_axis[axis] = indexes
        return by_axis
