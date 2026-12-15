"""Unified dataset image and result file record models."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Generic, Self, TypeVar

from polystore.base import ImageSamplingRequest, ImageSamplingResult
from polystore.filemanager import FileManager
from polystore.virtual_workspace import SourcePixelRef
from python_introspect import JsonValue

from arraypipe.dataset_sources.file_inventory import (
    DatasetFileInventoryQuery,
    DatasetFileKind,
)
from arraypipe.io.result_file_formats import ResultFileFormat
from arraypipe.payload.image_file_serialization import ImageFileFormat
from arraypipe.source.source_projection import SourceProjection
from arraypipe.dataset_sources.workspace_path_lookup import VirtualPathFieldsMixin

FILE_NAME_FIELD = "filename"
"""Metadata field of every file record that holds the name a file table shows."""

RecordT = TypeVar("RecordT")


@dataclass(frozen=True)
class DatasetRecordInventory(Generic[RecordT]):
    """Shared root and records contract for dataset file inventories."""

    dataset_root: Path
    records: tuple[RecordT, ...]

    @classmethod
    def empty(cls, dataset_root: Path) -> Self:
        return cls(dataset_root=dataset_root, records=())


@dataclass(frozen=True, kw_only=True)
class MetadataSourceRefMixin:
    """Shared metadata, source_ref, source_projection declarations."""

    metadata: Mapping[str, JsonValue] = field(default_factory=dict)
    source_ref: SourcePixelRef | None = None
    source_projection: SourceProjection | None = None


@dataclass(frozen=True, kw_only=True)
class DatasetVirtualPathFieldsMixin(VirtualPathFieldsMixin):
    """Shared required virtual and physical source paths for dataset image records."""

    source_path: str


@dataclass(frozen=True, kw_only=True)
class OptionalDatasetVirtualPathFieldsMixin:
    """Shared optional virtual and physical source paths for dataset file records."""

    virtual_path: str | None = None
    full_virtual_path: str | None = None
    source_path: str | None = None


@dataclass(frozen=True, kw_only=True)
class DatasetFileRecordIdentityMixin(OptionalDatasetVirtualPathFieldsMixin):
    """Shared identity and path declarations for unified dataset file records."""

    kind: DatasetFileKind
    key: str
    relative_path: str | None = None
    full_path: str | None = None


@dataclass(frozen=True, kw_only=True)
class DatasetImageRecord(DatasetVirtualPathFieldsMixin, MetadataSourceRefMixin):
    """One image exposed by a dataset, including virtual and physical identity."""

    backend: str

    @property
    def source_path_obj(self) -> Path:
        return Path(self.source_path)

    @property
    def size_bytes(self) -> int | None:
        source_path = self.source_path_obj
        if not source_path.exists():
            return None
        return source_path.stat().st_size

    def sample(
        self,
        filemanager: FileManager,
        *,
        dataset_root: Path,
        request: ImageSamplingRequest,
    ) -> ImageSamplingResult:
        """Sample this record through its exact source reference when available."""

        if self.source_ref is not None:
            return filemanager.sample_source_ref(
                self.source_ref,
                base_path=dataset_root,
                request=request,
            )
        return filemanager.sample(self.full_virtual_path, self.backend, request)


@dataclass(frozen=True, kw_only=True)
class RelativeFullPathFields:
    """Shared relative and full filesystem path fields for result file records."""

    relative_path: str
    full_path: str


@dataclass(frozen=True, kw_only=True)
class DatasetResultFileRecord(RelativeFullPathFields, MetadataSourceRefMixin):
    """One analysis result artifact exposed by a dataset metadata handler."""

    file_format: type[ResultFileFormat]

    @property
    def full_path_obj(self) -> Path:
        return Path(self.full_path)


@dataclass(frozen=True, kw_only=True)
class DatasetFileRecord(DatasetFileRecordIdentityMixin, MetadataSourceRefMixin):
    """Unified file record shape shared by browser and agent projections."""

    file_format: type[ResultFileFormat] | None = None

    def require_image_source_ref(self) -> SourcePixelRef:
        """Return the inventory-authored source for an admitted native image."""
        if self.streamable_image_path is None or self.source_ref is None:
            raise ValueError("Streamable image requires an inventory source reference.")
        return self.source_ref

    def result_file_target(self) -> tuple[type[ResultFileFormat], Path] | None:
        """Return ``(file_format, full_path)`` when this record addresses a browsable result file."""
        if self.file_format is None or self.full_path is None:
            return None
        return (self.file_format, Path(self.full_path))

    @property
    def streamable_image_path(self) -> str | None:
        """Expose ordinary images and registered native image secondaries."""
        return self.kind.streamable_image_path(
            key=self.key,
            full_path=self.full_path,
            is_image_path=ImageFileFormat.is_image_path,
            require_image_path=ImageFileFormat.require_path,
        )

    @property
    def streamable_roi_path(self) -> str | None:
        """Expose ROI artifacts through their declared result format."""
        return self.kind.streamable_roi_path(
            key=self.key,
            full_path=self.full_path,
            roi_stream_path=self.file_format.viewer_stream_path,
        )

    @property
    def streamable_path(self) -> str | None:
        """Return the exact address this record declares for viewer streaming."""
        return self.streamable_image_path or self.streamable_roi_path

    @classmethod
    def from_image(cls, record: DatasetImageRecord) -> DatasetFileRecord:
        return cls(
            kind=DatasetFileKind.IMAGE,
            key=record.virtual_path,
            metadata=record.metadata,
            virtual_path=record.virtual_path,
            full_virtual_path=record.full_virtual_path,
            source_path=record.source_path,
            source_ref=record.source_ref,
            source_projection=record.source_projection,
        )

    @classmethod
    def from_result(cls, record: DatasetResultFileRecord) -> DatasetFileRecord:
        return cls(
            kind=DatasetFileKind.RESULT,
            key=record.relative_path,
            metadata=record.metadata,
            relative_path=record.relative_path,
            full_path=record.full_path,
            file_format=record.file_format,
            source_ref=record.source_ref,
            source_projection=record.source_projection,
        )

    def matches(self, query: DatasetFileInventoryQuery) -> bool:
        if query.kinds and self.kind not in query.kinds:
            return False
        if not query.matches_paths(
            (
                self.key,
                self.virtual_path,
                self.full_virtual_path,
                self.source_path,
                self.relative_path,
                self.full_path,
            )
        ):
            return False
        return query.component_filters.matches(self.metadata)

    def for_record_inventory_source_projection(self, image_path, builder, projections) -> None:
        """Populate source-workspace projection maps from this record's inventory binding."""
        if self.source_ref is None:
            return
        builder.record_workspace_source_path(image_path, self.source_ref)
        if self.metadata:
            builder.record_source_metadata(image_path, self.metadata)
        if self.source_projection is not None:
            projections[image_path] = self.source_projection

    def as_result_file_record(self) -> DatasetResultFileRecord | None:
        """Project this record into a previewable result file when complete."""
        if (
            self.relative_path is None
            or self.full_path is None
            or self.file_format is None
        ):
            return None
        return self.kind.result_file_record(
            relative_path=self.relative_path,
            full_path=self.full_path,
            file_format=self.file_format,
            metadata=self.metadata,
            record_cls=DatasetResultFileRecord,
        )

    def as_streamable_record_tuple(self) -> tuple[DatasetFileRecord, ...]:
        """Return ``(self,)`` when this record carries a streamable image path."""
        return () if self.streamable_image_path is None else (self,)

    def for_record_stream_files(self) -> bool:
        """Whether this record contributes a streamable ROI artifact."""
        return self.streamable_roi_path is not None


@dataclass(frozen=True)
class DatasetFileInventoryQueryResult:
    """Bounded query result for unified dataset file records."""

    records: tuple[DatasetFileRecord, ...]
    total_count: int
    offset: int
    limit: int
    truncated_count: int


class DatasetFileRecordNotFoundError(ValueError):
    """Raised when no unified dataset inventory record matches an explicit path."""


class DatasetFileRecordAmbiguityError(ValueError):
    """Raised with the typed records behind an ambiguous file address."""

    def __init__(
        self,
        file_path: str,
        records: tuple[DatasetFileRecord, ...],
        *,
        matched_basename: bool,
    ) -> None:
        self.file_path = file_path
        self.records = records
        self.matched_basename = matched_basename
        if matched_basename:
            message = f"File basename {file_path!r} is ambiguous."
        else:
            message = f"File path {file_path!r} matched multiple records."
        super().__init__(message)


def file_size_label(file_path: Path) -> str:
    if not file_path.exists():
        return "N/A"
    size_bytes = file_path.stat().st_size
    if size_bytes < 1024:
        return f"{size_bytes} B"
    if size_bytes < 1024 * 1024:
        return f"{size_bytes / 1024:.1f} KB"
    return f"{size_bytes / (1024 * 1024):.1f} MB"


def file_modified_label(file_path: Path) -> str:
    if not file_path.exists():
        return "N/A"
    return datetime.fromtimestamp(file_path.stat().st_mtime).isoformat(
        timespec="seconds"
    )
