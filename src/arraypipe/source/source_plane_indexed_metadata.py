from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property

from arraypipe.axes.axis_declarations import Axis, AxisFamily, StackAxis
from arraypipe.source.source_image_identity import (
    SourceComponentMetadata,
    common_source_component_metadata,
)
from arraypipe.dataset_sources.source_matching import (
    source_component_metadata_value,
    source_metadata_value,
)
from arraypipe.dataset_sources.source_metadata import (
    SOURCE_PLANE_COUNT_FIELD,
    SOURCE_PLANE_INDEX_FIELD,
    SourceMetadataFields,
)



@dataclass(frozen=True, slots=True)
class SourcePlaneIndexedMetadata:
    """Source metadata for one indexed plane inside a single source image."""

    scalar_metadata: SourceComponentMetadata
    scalar_plane_index: int
    source_plane_count: int

    @staticmethod
    def projected_component() -> type[Axis]:
        """Return the stack axis that indexed source-plane metadata represents."""
        return AxisFamily.active().one(StackAxis)

    @classmethod
    def for_metadata(
        cls,
        metadata: SourceComponentMetadata,
    ) -> SourcePlaneMetadataSource:
        """Bind source component metadata for indexed source-plane parsing."""
        return SourcePlaneMetadataSource(source_metadata=metadata)

    @staticmethod
    def parse_source_plane_value(value: str, *, field_name: str) -> int:
        try:
            return int(value)
        except ValueError as exc:
            raise ValueError(
                f"Source-plane metadata field {field_name!r} must be numeric, "
                f"got {value!r}."
            ) from exc

    def validate_scalar_plane_index(self) -> None:
        if not 0 <= self.scalar_plane_index < self.source_plane_count:
            raise ValueError(
                "Source-plane metadata index is outside the declared plane "
                f"domain: {self.scalar_plane_index} for "
                f"{self.source_plane_count} planes."
            )

    def component_metadata(self) -> tuple[SourceComponentMetadata, ...]:
        return tuple(
            self.component_metadata_for_plane(plane_index)
            for plane_index in range(self.source_plane_count)
        )

    def component_metadata_for_plane(
        self,
        plane_index: int,
    ) -> SourceComponentMetadata:
        metadata = SourceMetadataFields.with_fields(
            SourceMetadataFields.composition_snapshot(self.scalar_metadata),
            {
                SOURCE_PLANE_INDEX_FIELD: str(plane_index),
                SOURCE_PLANE_COUNT_FIELD: str(self.source_plane_count),
            },
            components=(
                (self.projected_component(), self.stack_value_for_plane(plane_index)),
            ),
        )
        return SourceMetadataFields.readonly_snapshot(metadata)

    def stack_value_for_plane(self, plane_index: int) -> int:
        stack_axis = self.projected_component()
        scalar_value = source_component_metadata_value(self.scalar_metadata, stack_axis)
        if scalar_value is None:
            return plane_index + 1
        try:
            first_value = int(scalar_value) - self.scalar_plane_index
        except ValueError as exc:
            raise ValueError(
                f"Source-plane metadata {stack_axis.name} must be numeric when "
                f"expanding indexed plane provenance, got {scalar_value!r}."
            ) from exc
        return first_value + plane_index

    def common_component_metadata(self) -> SourceComponentMetadata | None:
        return common_source_component_metadata(self.component_metadata())


@dataclass(frozen=True)
class SourcePlaneMetadataSource:
    """Source component metadata bound for indexed source-plane parsing."""

    source_metadata: SourceComponentMetadata

    @cached_property
    def declared(self) -> SourcePlaneIndexedMetadata | None:
        index_value = source_metadata_value(self.source_metadata, SOURCE_PLANE_INDEX_FIELD)
        count_value = source_metadata_value(self.source_metadata, SOURCE_PLANE_COUNT_FIELD)
        if index_value is None and count_value is None:
            return None
        if index_value is None or count_value is None:
            raise ValueError(
                "Source-plane metadata must carry both "
                f"{SOURCE_PLANE_INDEX_FIELD!r} and {SOURCE_PLANE_COUNT_FIELD!r}."
            )
        return SourcePlaneIndexedMetadata(
            scalar_metadata=self.source_metadata,
            scalar_plane_index=SourcePlaneIndexedMetadata.parse_source_plane_value(
                index_value,
                field_name=SOURCE_PLANE_INDEX_FIELD,
            ),
            source_plane_count=SourcePlaneIndexedMetadata.parse_source_plane_value(
                count_value,
                field_name=SOURCE_PLANE_COUNT_FIELD,
            ),
        )

    def declared_metadata(self) -> SourcePlaneIndexedMetadata | None:
        """Return exact source-plane semantics declared by source metadata."""
        indexed_metadata = self.declared
        if indexed_metadata is None:
            return None
        indexed_metadata.validate_scalar_plane_index()
        return indexed_metadata

    def for_expected_plane_count(
        self,
        expected_plane_count: int,
    ) -> SourcePlaneIndexedMetadata | None:
        indexed_metadata = self.declared
        if indexed_metadata is None:
            return None
        if indexed_metadata.source_plane_count != expected_plane_count:
            raise ValueError(
                "Declared source-plane count conflicts with the owning runtime "
                f"axis: {indexed_metadata.source_plane_count} != "
                f"{expected_plane_count}."
            )
        indexed_metadata.validate_scalar_plane_index()
        return indexed_metadata

    def for_scalar_origin(
        self,
        source_plane_count: int,
    ) -> SourcePlaneIndexedMetadata | None:
        indexed_metadata = self.declared
        if indexed_metadata is None:
            return None
        if indexed_metadata.source_plane_count != source_plane_count:
            raise ValueError(
                "Volumetric source metadata plane count disagrees with image "
                f"shape: {indexed_metadata.source_plane_count} != {source_plane_count}."
            )
        indexed_metadata.validate_scalar_plane_index()
        return indexed_metadata

    def for_runtime_stack_origin(
        self,
        source_plane_count: int,
    ) -> SourcePlaneIndexedMetadata | None:
        indexed_metadata = self.for_scalar_origin(source_plane_count)
        if indexed_metadata is not None:
            return indexed_metadata
        scalar_axis_value = source_component_metadata_value(
            self.source_metadata,
            SourcePlaneIndexedMetadata.projected_component(),
        )
        if scalar_axis_value is None:
            return None
        indexed_metadata = SourcePlaneIndexedMetadata(
            scalar_metadata=self.source_metadata,
            scalar_plane_index=0,
            source_plane_count=source_plane_count,
        )
        indexed_metadata.validate_scalar_plane_index()
        return indexed_metadata
