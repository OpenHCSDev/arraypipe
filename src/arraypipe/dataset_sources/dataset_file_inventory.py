from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from arraypipe.dataset_sources.file_inventory import (
    DatasetFileInventoryQuery,
    DatasetFileKind,
)
from arraypipe.dataset_sources.file_records import (
    DatasetFileInventoryQueryResult,
    DatasetFileRecord,
    DatasetFileRecordAmbiguityError,
    DatasetFileRecordNotFoundError,
    DatasetImageRecord,
    DatasetResultFileRecord,
)
from arraypipe.dataset_sources.image_inventory import DatasetImageInventory
from arraypipe.dataset_sources.result_file_inventory import DatasetResultFileInventory
from arraypipe.dataset_sources.source import DatasetSource
from polystore.filemanager import FileManager


@dataclass(frozen=True)
class DatasetFileInventory:
    """Unified dataset file inventory shared by UI and agent services."""

    dataset_root: Path
    image_records: tuple[DatasetImageRecord, ...]
    result_records: tuple[DatasetResultFileRecord, ...]
    scanned_result_file_count: int = 0

    @classmethod
    def from_orchestrator(
        cls,
        orchestrator,
        *,
        all_subdirs: bool = True,
    ) -> DatasetFileInventory:
        image_inventory = DatasetImageInventory.from_orchestrator(
            orchestrator,
            all_subdirs=all_subdirs,
        )
        result_inventory = DatasetResultFileInventory.from_orchestrator(orchestrator)
        return cls.from_inventories(image_inventory, result_inventory)

    @classmethod
    def from_handler(
        cls,
        *,
        dataset_root: Path,
        handler: DatasetSource,
        filemanager: FileManager,
        backend: str,
        path_config=None,
        all_subdirs: bool = True,
    ) -> DatasetFileInventory:
        """Build the same file inventory shape when only a handler is available."""
        source_projection = DatasetImageInventory._projection(
            dataset_root,
            handler.metadata_handler,
            filemanager,
        )
        image_inventory = (
            DatasetImageInventory.from_handler_with_projection(
                dataset_root=dataset_root,
                handler=handler,
                filemanager=filemanager,
                backend=backend,
                source_projection=source_projection,
            )
            if source_projection is not None
            else DatasetImageInventory.from_handler_unprojected(
                dataset_root=dataset_root,
                handler=handler,
                filemanager=filemanager,
                backend=backend,
                all_subdirs=all_subdirs,
            )
        )
        if path_config is None:
            result_inventory = DatasetResultFileInventory.from_handler(
                dataset_root=dataset_root,
                metadata_handler=handler.metadata_handler,
                parser=handler.parser,
            )
        else:
            result_inventory = (
                DatasetResultFileInventory.from_handler_and_configured_output_root(
                    dataset_root=dataset_root,
                    metadata_handler=handler.metadata_handler,
                    parser=handler.parser,
                    path_config=path_config,
                )
            )
        return cls.from_inventories(image_inventory, result_inventory)

    @classmethod
    def from_inventories(
        cls,
        image_inventory: DatasetImageInventory,
        result_inventory: DatasetResultFileInventory,
    ) -> DatasetFileInventory:
        """Project image and result inventories into the unified file shape."""
        return cls(
            dataset_root=image_inventory.dataset_root,
            image_records=image_inventory.records,
            result_records=result_inventory.records,
            scanned_result_file_count=result_inventory.scanned_file_count,
        )

    @property
    def image_inventory(self) -> DatasetImageInventory:
        return DatasetImageInventory(
            dataset_root=self.dataset_root,
            records=self.image_records,
        )

    @property
    def result_inventory(self) -> DatasetResultFileInventory:
        return DatasetResultFileInventory(
            dataset_root=self.dataset_root,
            records=self.result_records,
            scanned_file_count=self.scanned_result_file_count,
        )

    def file_records(
        self,
        *,
        kinds: tuple[DatasetFileKind, ...] = (),
    ) -> tuple[DatasetFileRecord, ...]:
        """Return images and result artifacts in a common query shape."""
        records = (
            *(DatasetFileRecord.from_image(record) for record in self.image_records),
            *(DatasetFileRecord.from_result(record) for record in self.result_records),
        )
        if not kinds:
            return records
        return tuple(record for record in records if record.kind in kinds)

    def query_files(
        self,
        query: DatasetFileInventoryQuery,
    ) -> DatasetFileInventoryQueryResult:
        """Return a bounded file query over image and result records."""
        normalized = query.normalized()
        matched = tuple(
            record
            for record in self.file_records(kinds=normalized.kinds)
            if record.matches(normalized)
        )
        start = normalized.offset
        stop = start + normalized.limit
        records = matched[start:stop] if normalized.limit else ()
        return DatasetFileInventoryQueryResult(
            records=records,
            total_count=len(matched),
            offset=start,
            limit=normalized.limit,
            truncated_count=max(0, len(matched) - start - len(records)),
        )

    def require_stream_record(
        self,
        file_path: str,
        *,
        kinds: tuple[DatasetFileKind, ...] = (),
    ) -> DatasetFileRecord:
        """Resolve one viewer-stream record by its declared streaming address.

        A physical image may be projected both as a metadata-bearing image and
        as a result artifact.  Those semantic records remain visible to general
        inventory queries, while an explicit streaming address selects the one
        that declares that exact address for streaming.
        """
        return _DatasetFilePathLookup(self, file_path).require_stream_record(
            kinds=kinds
        )


@dataclass(frozen=True, slots=True)
class _DatasetFilePathLookup:
    """Resolve one file path against a DatasetFileInventory."""

    inventory: DatasetFileInventory
    file_path: str

    def require_record(
        self,
        *,
        kinds: tuple[DatasetFileKind, ...] = (),
    ) -> DatasetFileRecord:
        """Return a uniquely matching image or result record from this inventory."""
        records = self.inventory.file_records(kinds=kinds)
        try:
            return self.require_from(records)
        except DatasetFileRecordNotFoundError as exc:
            if not kinds:
                raise
            unfiltered_record = self.require_from(self.inventory.file_records())
            requested = ", ".join(kind.value for kind in kinds)
            raise ValueError(
                f"File path {self.file_path!r} exists as kind "
                f"{unfiltered_record.kind.value!r}, but is excluded by the "
                f"requested kind filter ({requested})."
            ) from exc

    def require_stream_record(
        self,
        *,
        kinds: tuple[DatasetFileKind, ...] = (),
    ) -> DatasetFileRecord:
        try:
            return self.require_record(kinds=kinds)
        except DatasetFileRecordAmbiguityError as exc:
            direct_stream_matches = tuple(
                record
                for record in exc.records
                if record.streamable_path == self.file_path
            )
            if len(direct_stream_matches) == 1:
                return direct_stream_matches[0]
            raise

    def require_from(
        self,
        records: tuple[DatasetFileRecord, ...],
    ) -> DatasetFileRecord:
        """Resolve this path from an already selected record collection."""
        exact_matches = tuple(
            record
            for record in records
            if self.file_path
            in {
                value
                for value in (
                    record.key,
                    record.virtual_path,
                    record.full_virtual_path,
                    record.source_path,
                    record.relative_path,
                    record.full_path,
                )
                if value is not None
            }
        )
        if len(exact_matches) == 1:
            return exact_matches[0]
        if len(exact_matches) > 1:
            raise DatasetFileRecordAmbiguityError(
                self.file_path,
                exact_matches,
                matched_basename=False,
            )

        basename_matches = tuple(
            record
            for record in records
            if any(
                Path(value).name == self.file_path
                for value in (
                    record.key,
                    record.virtual_path,
                    record.full_virtual_path,
                    record.source_path,
                    record.relative_path,
                    record.full_path,
                )
                if value is not None
            )
        )
        if len(basename_matches) == 1:
            return basename_matches[0]
        if len(basename_matches) > 1:
            raise DatasetFileRecordAmbiguityError(
                self.file_path,
                basename_matches,
                matched_basename=True,
            )
        raise DatasetFileRecordNotFoundError(
            f"File path {self.file_path!r} was not found in the dataset."
        )
