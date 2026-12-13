"""Dataset result-file inventory discovery and inspection."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from polystore.constants import Backend
from polystore.virtual_workspace import SourcePixelRef
from python_introspect import JsonValue

from arraypipe.dataset_sources.file_records import (
    FILE_NAME_FIELD,
    DatasetResultFileRecord,
    file_modified_label,
    file_size_label,
)
from arraypipe.dataset_sources.interfaces import MetadataHandler
from arraypipe.dataset_sources.metadata_component_values import AnalysisResultDirectory
from arraypipe.io.result_file_formats import ResultFileFormat
from arraypipe.payload.image_file_serialization import ImageFileFormat
from arraypipe.pipeline.path_planner import PathPlannerPathAuthority


@dataclass(frozen=True)
class DatasetResultFileInventory:
    """Inventory of dataset analysis artifacts resolved through metadata authority."""

    dataset_root: Path
    records: tuple[DatasetResultFileRecord, ...]
    scanned_file_count: int = 0

    @classmethod
    def from_orchestrator(
        cls,
        orchestrator,
    ) -> DatasetResultFileInventory:
        dataset_root = Path(orchestrator.dataset_root)
        handler = orchestrator.source_handler
        if handler is None:
            return cls.from_configured_output_root(
                dataset_root=dataset_root,
                path_config=orchestrator.get_effective_config().path_planning_config,
            )
        return cls.from_handler_and_configured_output_root(
            dataset_root=dataset_root,
            metadata_handler=handler.metadata_handler,
            parser=handler.parser,
            path_config=orchestrator.get_effective_config().path_planning_config,
        )

    @classmethod
    def from_handler_and_configured_output_root(
        cls,
        *,
        dataset_root: Path,
        metadata_handler: MetadataHandler,
        parser,
        path_config,
    ) -> DatasetResultFileInventory:
        """Read handler-declared artifacts plus the configured output root."""
        handler_inventory = cls.from_directories(
            dataset_root=dataset_root,
            result_directories=metadata_handler.at(dataset_root).analysis_result_directories(),
            parser=parser,
        )
        direct_output_inventory = cls.from_configured_output_root(
            dataset_root=dataset_root,
            path_config=path_config,
            parser=parser,
        )
        source_output_inventory = cls.from_configured_source_output_root(
            dataset_root=dataset_root,
            path_config=path_config,
            parser=parser,
        )
        return cls._merged(
            dataset_root=dataset_root,
            inventories=(
                handler_inventory,
                direct_output_inventory,
                source_output_inventory,
            ),
        )

    @classmethod
    def from_configured_source_output_root(
        cls,
        *,
        dataset_root: Path,
        path_config,
        parser=None,
    ) -> DatasetResultFileInventory:
        """Read artifacts from the output dataset planned for a source dataset."""
        output_dataset_root = PathPlannerPathAuthority.build_output_dataset_root(
            dataset_root,
            path_config,
        )
        return cls.from_configured_output_root(
            dataset_root=output_dataset_root,
            path_config=path_config,
            parser=parser,
        )

    @classmethod
    def configured_output_result_directory(
        cls,
        *,
        dataset_root: Path,
        path_config,
    ) -> AnalysisResultDirectory | None:
        """Return the result directory for an already-built output root, if present."""
        if not path_config.sub_dir:
            return None
        result_path = PathPlannerPathAuthority.analysis_results_dir_for(
            dataset_root / path_config.sub_dir,
        )
        if not result_path.is_dir():
            return None

        return AnalysisResultDirectory(
            subdirectory_name=path_config.sub_dir,
            path=result_path,
        )

    @staticmethod
    def _merged(
        *,
        dataset_root: Path,
        inventories: tuple[DatasetResultFileInventory, ...],
    ) -> DatasetResultFileInventory:
        records_by_path: dict[str, DatasetResultFileRecord] = {}
        scanned_file_count = 0
        for inventory in inventories:
            scanned_file_count += inventory.scanned_file_count
            # The handler's declared inventory precedes path-only projections.
            # Do not discard its typed source binding on duplicate discovery.
            for record in inventory.records:
                records_by_path.setdefault(record.full_path, record)
        return DatasetResultFileInventory(
            dataset_root=dataset_root,
            records=tuple(
                sorted(
                    records_by_path.values(), key=lambda record: record.relative_path
                )
            ),
            scanned_file_count=scanned_file_count,
        )

    @classmethod
    def from_directories(
        cls,
        *,
        dataset_root: Path,
        result_directories: tuple[AnalysisResultDirectory, ...],
        parser,
    ) -> DatasetResultFileInventory:
        records: list[DatasetResultFileRecord] = []
        scanned_file_count = 0
        for result_directory in result_directories:
            directory_records, directory_count = cls._records_from_directory(
                dataset_root=dataset_root,
                result_directory=result_directory,
                parser=parser,
            )
            records.extend(directory_records)
            scanned_file_count += directory_count
        return cls(
            dataset_root=dataset_root,
            records=tuple(sorted(records, key=lambda record: record.relative_path)),
            scanned_file_count=scanned_file_count,
        )

    @classmethod
    def from_handler(
        cls,
        *,
        dataset_root: Path,
        metadata_handler: MetadataHandler,
        parser,
    ) -> DatasetResultFileInventory:
        return cls.from_directories(
            dataset_root=dataset_root,
            result_directories=metadata_handler.at(dataset_root).analysis_result_directories(),
            parser=parser,
        )

    @classmethod
    def from_configured_output_root(
        cls,
        *,
        dataset_root: Path,
        path_config,
        parser=None,
    ) -> DatasetResultFileInventory:
        """Read artifacts from the output-root layout declared by path planning."""
        if not path_config.sub_dir:
            return cls(dataset_root=dataset_root, records=())
        result_directory = cls.configured_output_result_directory(
            dataset_root=dataset_root,
            path_config=path_config,
        )
        if result_directory is None:
            return cls(dataset_root=dataset_root, records=())
        return cls.from_directories(
            dataset_root=dataset_root,
            result_directories=(result_directory,),
            parser=parser,
        )

    @classmethod
    def _records_from_directory(
        cls,
        *,
        dataset_root: Path,
        result_directory: AnalysisResultDirectory,
        parser,
    ) -> tuple[tuple[DatasetResultFileRecord, ...], int]:
        inventory = cls.from_directory_files(
            dataset_root=dataset_root,
            result_directory=result_directory,
            file_paths=(
                path for path in result_directory.path.rglob("*") if path.is_file()
            ),
            parser=parser,
        )
        return inventory.records, inventory.scanned_file_count

    @classmethod
    def from_directory_files(
        cls,
        *,
        dataset_root: Path,
        result_directory: AnalysisResultDirectory,
        file_paths: Iterable[Path],
        parser=None,
    ) -> DatasetResultFileInventory:
        """Project exact directory files admitted by a caller's read authority.

        This is also the shared record builder for handler-declared directories.
        Without a parser, paths identify files only, not acquisition components.
        """
        records: list[DatasetResultFileRecord] = []
        scanned_file_count = 0
        for file_path in sorted(file_paths):
            scanned_file_count += 1
            file_format = cls._result_file_format(file_path)
            if file_format is None:
                continue
            relative_path = file_path.relative_to(dataset_root)
            projection = result_directory.source_binding_for(
                str(relative_path), str(file_path)
            )
            metadata: dict[str, JsonValue] = {
                FILE_NAME_FIELD: str(relative_path),
                "type": file_format.name,
                "size": file_size_label(file_path),
                "modified": file_modified_label(file_path),
                "result_subdirectory": result_directory.subdirectory_name,
                "full_path": str(file_path),
            }
            if projection is not None:
                metadata.update(projection.source_metadata)
            elif parser is not None:
                parsed = parser.parse_filename(file_path.name)
                if parsed:
                    metadata.update(parsed.wire_mapping())
            records.append(
                DatasetResultFileRecord(
                    relative_path=str(relative_path),
                    full_path=str(file_path),
                    file_format=file_format,
                    metadata=metadata,
                    source_projection=projection,
                    source_ref=(
                        projection.ref
                        if projection is not None
                        else (
                            SourcePixelRef(
                                backend=Backend.DISK.value,
                                backend_address=str(file_path),
                            )
                            if ImageFileFormat.is_image_path(file_path)
                            else None
                        )
                    ),
                )
            )
        return cls(
            dataset_root=dataset_root,
            records=tuple(records),
            scanned_file_count=scanned_file_count,
        )

    @staticmethod
    def _result_file_format(file_path: Path) -> type[ResultFileFormat] | None:
        if ImageFileFormat.is_image_path(file_path):
            return ImageFileFormat.require_path(file_path).browser_file_format
        return ResultFileFormat.for_suffix_of(file_path)
