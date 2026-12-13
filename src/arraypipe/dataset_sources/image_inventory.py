"""Public dataset image and unified file inventory helpers."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from polystore.filemanager import FileManager
from polystore.virtual_workspace import SourcePixelRef
from python_introspect import JsonValue

import arraypipe.util.numpy_jsonable  # noqa: F401  (numpy values in to_jsonable)
from arraypipe.dataset_sources.file_records import (
    FILE_NAME_FIELD,
    DatasetImageRecord,
    DatasetRecordInventory,
    file_modified_label,
    file_size_label,
)
from arraypipe.dataset_sources.interfaces import MetadataHandler
from arraypipe.dataset_sources.source import DatasetSource
from arraypipe.source.source_projection import SourceProjection
from arraypipe.source.source_workspace_projection import VirtualWorkspaceSourceProjection
from arraypipe.source.source_workspace_projection_cache import WorkspaceSourceProjections
from arraypipe.source.workspace_path_lookup import VirtualWorkspacePathLookup


@dataclass(frozen=True)
class DatasetImageInventory(DatasetRecordInventory[DatasetImageRecord]):
    """Inventory of dataset images resolved through dataset metadata authority."""

    @classmethod
    def from_read_only_handler(
        cls,
        *,
        dataset_root: Path,
        handler: DatasetSource,
        filemanager: FileManager,
    ) -> DatasetImageInventory:
        """Inventory the selected metadata owner, not a different source domain.

        Acquisition owners expose their exact physical dataset. Workspace owners
        retain the persisted projection. Neither path prepares or rewrites it.
        """

        handler.register_source_backends(filemanager)
        source_dataset = handler.metadata_handler.at(dataset_root).source_dataset()
        if source_dataset is not None:
            return cls.from_source_dataset(
                dataset_root=dataset_root,
                handler=handler,
                filemanager=filemanager,
                source_dataset=source_dataset,
            )
        source_projection = cls._projection(
            dataset_root, handler.metadata_handler, filemanager
        )
        if source_projection is not None:
            handler.register_workspace_backends(dataset_root, filemanager)
            return cls.from_handler_with_projection(
                dataset_root=dataset_root,
                handler=handler,
                filemanager=filemanager,
                backend=handler.get_primary_backend(dataset_root, filemanager),
                source_projection=source_projection,
            )
        return cls.from_handler_unprojected(
            dataset_root=dataset_root,
            handler=handler,
            filemanager=filemanager,
            backend=handler.get_primary_backend(dataset_root, filemanager),
            all_subdirs=True,
        )

    @classmethod
    def from_orchestrator(
        cls,
        orchestrator,
        *,
        all_subdirs: bool = True,
    ) -> DatasetImageInventory:
        handler = orchestrator.source_handler
        if handler is None:
            orchestrator.initialize_source_handler()
            handler = orchestrator.source_handler
        if handler is None:
            return cls(dataset_root=Path(orchestrator.dataset_root), records=())
        dataset_root = Path(orchestrator.dataset_root)
        source_projection = cls._projection(
            dataset_root,
            handler.metadata_handler,
            orchestrator.filemanager,
        )
        backend = handler.get_primary_backend(
            orchestrator.dataset_root,
            orchestrator.filemanager,
        )
        if source_projection is not None:
            return cls.from_handler_with_projection(
                dataset_root=dataset_root,
                handler=handler,
                filemanager=orchestrator.filemanager,
                backend=backend,
                source_projection=source_projection,
            )
        return cls.from_handler_unprojected(
            dataset_root=dataset_root,
            handler=handler,
            filemanager=orchestrator.filemanager,
            backend=backend,
            all_subdirs=all_subdirs,
        )

    @classmethod
    def from_handler_with_projection(
        cls,
        *,
        dataset_root: Path,
        handler: DatasetSource,
        filemanager: FileManager,
        backend: str,
        source_projection: VirtualWorkspaceSourceProjection,
    ) -> DatasetImageInventory:
        image_files = tuple(sorted(source_projection.relative_virtual_paths()))
        records = tuple(
            cls._record_with_projection(
                dataset_root=dataset_root,
                image_file=image_file,
                handler=handler,
                projection=source_projection,
                filemanager=filemanager,
                backend=backend,
            )
            for image_file in image_files
        )
        return cls(dataset_root=dataset_root, records=records)

    @classmethod
    def from_handler_unprojected(
        cls,
        *,
        dataset_root: Path,
        handler: DatasetSource,
        filemanager: FileManager,
        backend: str,
        all_subdirs: bool = True,
    ) -> DatasetImageInventory:
        source_dataset = handler.metadata_handler.at(dataset_root).source_dataset()
        if source_dataset is not None:
            return cls.from_source_dataset(
                dataset_root=dataset_root,
                handler=handler,
                filemanager=filemanager,
                source_dataset=source_dataset,
            )
        image_files = handler.metadata_handler.at(dataset_root).list_image_files(
            all_subdirs=all_subdirs,
        )
        records = tuple(
            cls._record_unprojected(
                dataset_root=dataset_root,
                image_file=image_file,
                handler=handler,
                filemanager=filemanager,
                backend=backend,
            )
            for image_file in image_files
        )
        return cls(dataset_root=dataset_root, records=records)

    @classmethod
    def from_source_dataset(
        cls,
        *,
        dataset_root: Path,
        handler: DatasetSource,
        filemanager: FileManager,
        source_dataset,
    ) -> DatasetImageInventory:
        """Expose the metadata owner's exact acquisition planes, without writes."""

        parser = handler.require_filename_parser(
            "Exact source datasets require a filename parser for inventory projection."
        )
        return cls(
            dataset_root=dataset_root,
            records=tuple(
                cls._record_from_source_candidate(
                    dataset_root=dataset_root,
                    candidate=candidate,
                    handler=handler,
                    parser=parser,
                    filemanager=filemanager,
                )
                for candidate in source_dataset.candidates
            ),
        )

    @staticmethod
    def _record_from_source_candidate(
        *,
        dataset_root: Path,
        candidate,
        handler: DatasetSource,
        parser,
        filemanager: FileManager,
    ) -> DatasetImageRecord:
        address = candidate.declared_address
        if address is None:
            raise ValueError(
                f"Source candidate {candidate.relative_path!r} lacks an exact plane "
                "address for image inventory projection."
            )
        image_file = handler.construct_filename(
            parser.bind_declared_values(address.parsed_component_values())
        )
        return DatasetImageInventory._build_record(
            dataset_root=dataset_root,
            image_file=image_file,
            full_virtual_path=str(dataset_root / image_file),
            filemanager=filemanager,
            backend=candidate.source_ref.backend,
            source_ref=candidate.source_ref,
            resolved_metadata=dict(candidate.metadata),
            source_projection=None,
        )

    @staticmethod
    def _projection(
        dataset_root: Path,
        metadata_handler: MetadataHandler,
        filemanager: FileManager,
    ) -> VirtualWorkspaceSourceProjection | None:
        return WorkspaceSourceProjections.from_dataset_metadata(
            dataset_root=dataset_root,
            metadata_handler=metadata_handler,
            filemanager=filemanager,
        ).projection_if_available()

    @classmethod
    def _record_with_projection(
        cls,
        *,
        dataset_root: Path,
        image_file: str,
        handler: DatasetSource,
        projection: VirtualWorkspaceSourceProjection,
        filemanager: FileManager,
        backend: str,
    ) -> DatasetImageRecord:
        resolved_dataset_root = projection.resolve_dataset_root(dataset_root)
        full_virtual_path = str(resolved_dataset_root / image_file)
        lookup = VirtualWorkspacePathLookup.from_paths(
            image_file,
            full_virtual_path,
        )
        source_metadata = projection.source_metadata_for(lookup)
        resolved_metadata = (
            dict(source_metadata)
            if source_metadata is not None
            else cls._parsed_image_metadata(handler, image_file)
        )
        source_ref = projection.source_ref_for(lookup) or SourcePixelRef(
            backend=backend,
            backend_address=image_file,
        )
        return cls._build_record(
            dataset_root=resolved_dataset_root,
            image_file=image_file,
            full_virtual_path=full_virtual_path,
            filemanager=filemanager,
            backend=backend,
            source_ref=source_ref,
            resolved_metadata=resolved_metadata,
            source_projection=projection.source_projection_for(lookup),
        )

    @classmethod
    def _record_unprojected(
        cls,
        *,
        dataset_root: Path,
        image_file: str,
        handler: DatasetSource,
        filemanager: FileManager,
        backend: str,
    ) -> DatasetImageRecord:
        return cls._build_record(
            dataset_root=dataset_root,
            image_file=image_file,
            full_virtual_path=str(dataset_root / image_file),
            filemanager=filemanager,
            backend=backend,
            source_ref=SourcePixelRef(backend=backend, backend_address=image_file),
            resolved_metadata=cls._parsed_image_metadata(handler, image_file),
            source_projection=None,
        )

    @staticmethod
    def _parsed_image_metadata(
        handler: DatasetSource,
        image_file: str,
    ) -> dict[str, JsonValue]:
        parsed = handler.parse_image_path(image_file)
        return {} if parsed is None else dict(parsed.wire_mapping())

    @staticmethod
    def _build_record(
        *,
        dataset_root: Path,
        image_file: str,
        full_virtual_path: str,
        filemanager: FileManager,
        backend: str,
        source_ref: SourcePixelRef,
        resolved_metadata: Mapping[str, JsonValue],
        source_projection: SourceProjection | None,
    ) -> DatasetImageRecord:
        source_path = str(
            filemanager.source_path(
                source_ref.backend_address,
                source_ref.backend,
                base_path=dataset_root,
            )
        )
        metadata: dict[str, JsonValue] = {
            FILE_NAME_FIELD: image_file,
            "virtual_path": image_file,
            "full_virtual_path": full_virtual_path,
            "source_path": source_path,
            "type": "Image",
        }
        metadata.update(resolved_metadata)
        source_file = Path(source_path)
        metadata["size"] = file_size_label(source_file)
        metadata["modified"] = file_modified_label(source_file)
        return DatasetImageRecord(
            virtual_path=image_file,
            full_virtual_path=full_virtual_path,
            backend=backend,
            source_path=source_path,
            metadata=metadata,
            source_ref=source_ref,
            source_projection=source_projection,
        )

    def require_record(self, image_path: str) -> DatasetImageRecord:
        """Return the uniquely matching image record for a virtual or source path."""
        exact_matches = tuple(
            record
            for record in self.records
            if image_path
            in {
                record.virtual_path,
                record.full_virtual_path,
                record.source_path,
            }
        )
        if len(exact_matches) == 1:
            return exact_matches[0]
        if len(exact_matches) > 1:
            raise ValueError(f"Image path {image_path!r} matched multiple records.")

        basename_matches = tuple(
            record
            for record in self.records
            if Path(record.virtual_path).name == image_path
            or Path(record.source_path).name == image_path
        )
        if len(basename_matches) == 1:
            return basename_matches[0]
        if len(basename_matches) > 1:
            raise ValueError(f"Image basename {image_path!r} is ambiguous.")
        raise ValueError(f"Image path {image_path!r} was not found in the dataset.")
