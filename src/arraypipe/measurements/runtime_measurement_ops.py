"""Runtime table and subject query mixins for runtime_measurements."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import Any

from arraypipe.measurements.measurement_declarations import MeasurementScope
from arraypipe.measurements.measurement_dialect import MeasurementDialect
from arraypipe.payload.field_spec import FieldSpec
from arraypipe.payload.runtime_plane_projection import (
    RuntimeSliceProjectionDeclarationError,
)
from arraypipe.payload.runtime_tabular_values import ColumnarRows
from arraypipe.source.source_image_provenance import SourceImageProvenance


class MeasurementTableRuntimeOpsMixin(ABC):
    """Column delegation, slice count, and semantic identity ops for MeasurementTable."""

    rows: ColumnarRows
    subject: Any
    measurement_feature_owner: type[Any] | None
    source_image_name: str | None
    source_provenance: SourceImageProvenance

    @abstractmethod
    def runtime_slice_row_domain(self) -> tuple[int, ...] | None: ...

    @abstractmethod
    def _project_slice_index(self, plane_index: int) -> Any: ...

    @property
    def columns(self) -> Any:
        return self.rows.columns

    @property
    def fields(self) -> tuple[FieldSpec, ...]:
        return self.rows.fields

    def iter_row_mappings(self) -> Iterable[Mapping[str, object]]:
        return self.rows.iter_row_mappings()

    def value_for_slice(self, context: Any) -> Any:
        """Select the rows of one runtime slice."""

        selects_slice_rows = (
            context.axis.one_plane_per_runtime_slice
            and self.runtime_slice_row_domain() is not None
        )
        if not selects_slice_rows:
            return self
        return self._project_slice_index(context.require_plane_index())

    def runtime_slice_count(self) -> int | None:
        if self.runtime_slice_row_domain() is None:
            return None
        if self.source_provenance.source_plane_count > 0:
            return self.source_provenance.source_plane_count
        if self.source_provenance.source_identity.addressable:
            return None

        raise RuntimeSliceProjectionDeclarationError(
            "Runtime-slice measurement table requires declared source-plane "
            "provenance; row fields and row ordering cannot declare its axis."
        )

    @property
    def runtime_semantic_id(self) -> str:
        """Return the exact semantic partition represented by this table."""

        feature_owner = self.measurement_feature_owner
        feature_owner_name = (
            None
            if feature_owner is None
            else f"{feature_owner.__module__}.{feature_owner.__qualname__}"
        )
        return repr(
            (
                self.subject.identity_token,
                feature_owner_name,
                self.source_image_name,
            )
        )


class MeasurementSubjectQueryMixin:
    """Subject source-image, object-ID, and schema query hooks for MeasurementSubject."""

    scope: MeasurementScope
    name: str | None
    id_field: str | None

    @property
    def source_image_name(self) -> str | None:
        """Return the concrete source image represented by this subject, if any."""
        if self.name is None:
            return None
        return self.scope.source_image_name(
            self.name,
            MeasurementDialect.unqualified_sample_names(),
        )

    @property
    def object_name(self) -> str | None:
        """Return the concrete object set represented by this subject, if any."""
        return self.name if self.scope.is_object else None

    def resolve_query_object_mask(
        self,
        object_name: str,
        *,
        has_row_object_names: bool,
        mask_for_object: Callable[[str], Any],
    ) -> tuple[bool, Any]:
        """Return ``(matched, optional_row_mask)`` for a query targeting ``object_name``."""
        declared = self.object_name
        if declared is not None:
            return (declared == object_name, None)
        if not has_row_object_names:
            return (False, None)
        return (True, mask_for_object(object_name))

    @property
    def object_id_field(self) -> str | None:
        """Return the object identifier field represented by this subject."""
        return self.id_field if self.scope.is_object else None

    def object_id_field_in(self, columns: Sequence[str]) -> str | None:
        """Return the declared object-ID field when it is present in ``columns``."""
        declared = self.object_id_field
        if declared is not None and declared in columns:
            return declared
        return None

    def for_subject_feature_names(self, excluded: set[str]) -> None:
        """Handle table.subject presence for ColumnarMeasurementTableSchema.feature_names."""
        if self.object_id_field is not None:
            excluded.add(self.object_id_field)

    def for_subject_object_names(self, owner: Any) -> tuple[str, ...]:
        """Handle table.subject presence for ColumnarMeasurementTableSchema.object_names."""
        if self.object_name is not None:
            return (self.object_name,)
        return owner.distinct_object_names()

    def for_subject_tables_for_object_feature(self, schema: Any) -> bool:
        """Handle table.subject presence for ColumnarMeasurementTableSchema.tables_for_object_feature."""
        return self.object_id_field is not None and (not schema.object_names())

    def for_subject_table_summaries(
        self,
        query_object_name: str,
        schema: Any,
        object_mask: Any,
    ) -> Any:
        """Handle table.subject presence for MeasurementFeatureQuery.table_summaries."""
        if self.object_name is None:
            return schema.object_mask(query_object_name)
        return object_mask
