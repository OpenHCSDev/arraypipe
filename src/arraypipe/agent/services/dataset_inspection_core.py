"""Shared path, handler, inventory, and summary base for dataset inspection."""

from __future__ import annotations

from pathlib import Path
from typing import cast

from formbridge.contracts import AgentError, AgentWarning
from polystore.constants import Backend
from polystore.filemanager import FileManager
from zmqruntime.startup import EndpointStartupPhase, EndpointStartupStatus

from arraypipe.agent.dto.dataset_inspection import (
    DatasetPathInspectionRequest,
    LocalDatasetTarget,
)
from arraypipe.agent.dto.dataset_inspection_summary import (
    DatasetInspectionDefaults,
    DatasetInspectionImageRecordSummary,
    DatasetInspectionIssueCode,
    DatasetInspectionResultFilePreview,
    DatasetInspectionResultFileRecordSummary,
    DatasetInspectionResultFileSummary,
)
from arraypipe.agent.path_policy import AgentPathPolicy, AgentPathPolicyError
from arraypipe.agent.services.dataset_inspection_components import (
    _DATASET_METADATA_ERRORS,
    DatasetInspectionComponentMetadataAccess,
)
from arraypipe.agent.services.dataset_inspection_policies import (
    DatasetInspectionContext,
    DatasetInspectionFileManagerFactory,
    DatasetInspectionPathPlanningConfigProvider,
    DatasetInspectionText,
)
from arraypipe.config.pipeline_config import PathPlanningConfig
from arraypipe.source.dataset_file_inventory import DatasetFileInventory
from arraypipe.dataset_sources.file_inventory import DatasetFileSelection
from arraypipe.source.file_records import DatasetResultFileRecord
from arraypipe.source.image_inventory import DatasetImageInventory
from arraypipe.dataset_sources.metadata_component_values import AnalysisResultDirectory
from arraypipe.source.result_file_inventory import DatasetResultFileInventory
from arraypipe.source.result_preview import DatasetResultFilePreviewReader
from arraypipe.dataset_sources.source import DatasetSource, DatasetSourceChoice
from dataclasses import dataclass
from python_introspect import JsonObject
from arraypipe.agent.services.dataset_inspection_components import (
    backend_names,
    DatasetInspectionComponentCollection,
)
from arraypipe.agent.services.dataset_inspection_policies import (
    DatasetHandlerContext,
)
from arraypipe.dataset_sources.file_inventory import DatasetFileKind
from arraypipe.dataset_sources.filename_parser import FilenameParser


@dataclass(frozen=True)
class DatasetSourceInspector(DatasetHandlerContext):
    """Inspect one resolved dataset source handler and accumulate inspection warnings."""

    path_config: PathPlanningConfig
    metadata_access: DatasetInspectionComponentMetadataAccess
    warnings: list[AgentWarning]

    def metadata_file_path(self) -> str | None:
        try:
            metadata_path = self.handler.metadata_handler.at(
                self.dataset_path
            ).find_metadata_file()
            return str(metadata_path)
        except _DATASET_METADATA_ERRORS as exc:
            self.warnings.append(
                AgentWarning(
                    code=DatasetInspectionIssueCode.METADATA_FILE_UNAVAILABLE.value,
                    message=str(exc),
                )
            )
            return None

    def grid_dimensions(self) -> tuple[int, int] | None:
        try:
            return self.handler.metadata_handler.handle_grid_dimensions(
                self.dataset_path
            )
        except _DATASET_METADATA_ERRORS as exc:
            self.warnings.append(
                AgentWarning(
                    code=DatasetInspectionIssueCode.GRID_DIMENSIONS_UNAVAILABLE.value,
                    message=str(exc),
                )
            )
            return None

    def pixel_size(self) -> float | None:
        try:
            return self.handler.metadata_handler.handle_pixel_size(self.dataset_path)
        except _DATASET_METADATA_ERRORS as exc:
            self.warnings.append(
                AgentWarning(
                    code=DatasetInspectionIssueCode.PIXEL_SIZE_UNAVAILABLE.value,
                    message=str(exc),
                )
            )
            return None

    def available_backends(self) -> tuple[str, ...]:
        try:
            return backend_names(
                self.handler.available_backends(self.dataset_path)
            )
        except _DATASET_METADATA_ERRORS as exc:
            self.warnings.append(
                AgentWarning(
                    code=DatasetInspectionIssueCode.AVAILABLE_BACKENDS_UNAVAILABLE.value,
                    message=str(exc),
                )
            )
            return ()

    def parser(self, *, warn: bool = True) -> FilenameParser | None:
        try:
            return self.handler.parser
        except _DATASET_METADATA_ERRORS as exc:
            if warn:
                self.warnings.append(
                    AgentWarning(
                        code=DatasetInspectionIssueCode.PARSER_UNAVAILABLE.value,
                        message=str(exc),
                        hint=DatasetInspectionText.PARSER_HINT,
                    )
                )
            return None

    def file_inventory(
        self,
        parser: FilenameParser | None,
        query_kind: type[DatasetFileSelection],
        *,
        warn_on_recovered_listing_failure: bool = False,
    ) -> DatasetFileInventory:
        EndpointStartupStatus(
            EndpointStartupPhase.PREPARING_CAPABILITIES,
            "Reading dataset file inventory and native metadata",
        ).publish()
        image_inventory = DatasetImageInventory.empty(self.dataset_path)
        if query_kind.admits(DatasetFileKind.IMAGE):
            image_inventory = self.image_inventory()
        result_inventory = DatasetResultFileInventory.empty(self.dataset_path)
        if query_kind.admits(DatasetFileKind.RESULT) or not image_inventory.records:
            found_results = self.result_file_inventory(
                parser,
                warn_on_recovered_listing_failure=warn_on_recovered_listing_failure,
            )
            if query_kind.admits(DatasetFileKind.RESULT):
                result_inventory = found_results
            elif found_results.records:
                self.warnings.append(
                    AgentWarning(
                        code=DatasetInspectionIssueCode.RESULT_FILES_AVAILABLE.value,
                        message=(
                            "No image records were discoverable, but "
                            f"{len(found_results.records)} analysis result "
                            "artifact(s) were found."
                        ),
                        hint=DatasetInspectionText.RESULT_FILES_AVAILABLE_HINT,
                    )
                )
        return DatasetFileInventory.from_inventories(image_inventory, result_inventory)

    def image_inventory(self) -> DatasetImageInventory:
        try:
            return DatasetImageInventory.from_read_only_handler(
                dataset_root=self.dataset_path,
                handler=self.handler,
                filemanager=self.filemanager,
            )
        except _DATASET_METADATA_ERRORS as exc:
            self.warnings.append(
                AgentWarning(
                    code=DatasetInspectionIssueCode.IMAGE_FILE_LISTING_FAILED.value,
                    message=str(exc),
                    hint=DatasetInspectionText.LISTING_HINT,
                )
            )
            return DatasetImageInventory.empty(self.dataset_path)

    def result_file_inventory(
        self,
        parser: FilenameParser | None,
        *,
        warn_on_recovered_listing_failure: bool = True,
    ) -> DatasetResultFileInventory:
        try:
            return DatasetResultFileInventory.from_handler_and_configured_output_root(
                dataset_root=self.dataset_path,
                metadata_handler=self.handler.metadata_handler,
                parser=parser,
                path_config=self.path_config,
            )
        except _DATASET_METADATA_ERRORS as exc:
            output_inventory = DatasetResultFileInventory.from_configured_output_root(
                dataset_root=self.dataset_path,
                path_config=self.path_config,
                parser=parser,
            )
            if warn_on_recovered_listing_failure or not output_inventory.records:
                self.warnings.append(
                    AgentWarning(
                        code=DatasetInspectionIssueCode.RESULT_FILE_LISTING_FAILED.value,
                        message=str(exc),
                        hint=(
                            "The selected handler declared result directories that "
                            "could not be scanned read-only."
                        ),
                    )
                )
            return output_inventory

    def metadata_values(self) -> DatasetInspectionComponentCollection:
        try:
            return self.metadata_access.collect(
                self.handler.metadata_handler,
                self.dataset_path,
            )
        except _DATASET_METADATA_ERRORS as exc:
            self.warnings.append(
                AgentWarning(
                    code=DatasetInspectionIssueCode.METADATA_FILE_UNAVAILABLE.value,
                    message=str(exc),
                )
            )
            return DatasetInspectionComponentCollection.empty()

    def source_diagnostics(self) -> tuple[JsonObject, ...]:
        """Read structured diagnostics through the metadata-handler owner."""
        try:
            return tuple(
                dict(diagnostic)
                for diagnostic in self.handler.metadata_handler.at(
                    self.dataset_path
                ).source_diagnostics()
            )
        except _DATASET_METADATA_ERRORS as exc:
            self.warnings.append(
                AgentWarning(
                    code=(
                        DatasetInspectionIssueCode.SOURCE_DIAGNOSTICS_UNAVAILABLE.value
                    ),
                    message=str(exc),
                )
            )
            return ()


_DATASET_INSPECTION_ERRORS: tuple[type[Exception], ...] = (
    AgentPathPolicyError,
    OSError,
    LookupError,
    ValueError,
    TypeError,
    RuntimeError,
)


class DatasetInspectionCoreService:
    """Shared path resolution, source opening, and inventory projection primitives."""

    def __init__(
        self,
        path_policy: AgentPathPolicy | None = None,
        filemanager_factory: DatasetInspectionFileManagerFactory | None = None,
        path_config_provider: DatasetInspectionPathPlanningConfigProvider | None = None,
    ) -> None:
        self._path_policy = path_policy or AgentPathPolicy.from_environment()
        self._filemanager_factory = (
            filemanager_factory or DatasetInspectionFileManagerFactory()
        )
        self._path_config_provider = (
            path_config_provider or DatasetInspectionPathPlanningConfigProvider()
        )
        self._metadata_access = DatasetInspectionComponentMetadataAccess()

    def open_context(
        self,
        request: DatasetPathInspectionRequest,
    ) -> tuple[
        DatasetInspectionContext | None,
        tuple[AgentError, ...],
        tuple[AgentWarning, ...],
    ]:
        """Resolve the dataset handler/filemanager context without querying files."""
        return self._open_context(request)

    def resolve_dataset_path(
        self, dataset_path: str
    ) -> tuple[Path | None, tuple[AgentError, ...]]:
        """Resolve and validate a local dataset path without creating a handler."""
        return self._resolve_dataset_path(dataset_path)

    def resolve_readable_path(self, path: str) -> Path:
        """Resolve a readable resource through this service's injected policy."""
        return self._path_policy.assert_readable(path)

    def _open_context(
        self,
        request: DatasetPathInspectionRequest,
    ) -> tuple[
        DatasetInspectionContext | None,
        tuple[AgentError, ...],
        tuple[AgentWarning, ...],
    ]:
        dataset_path, path_errors = self._resolve_dataset_path(request.dataset_path)
        if path_errors:
            return None, path_errors, ()
        if dataset_path is None:
            raise RuntimeError("Dataset path resolution returned no path and no error.")

        filemanager = self._filemanager_factory.create()
        try:
            handler = self._create_handler(request, dataset_path, filemanager)
        except _DATASET_INSPECTION_ERRORS as exc:
            return (
                None,
                (
                    AgentError.from_exception(
                        DatasetInspectionIssueCode.HANDLER_DETECTION_FAILED.value,
                        exc,
                        hint=DatasetInspectionText.HANDLER_HINT,
                        path=str(dataset_path),
                    ),
                ),
                (),
            )

        warnings: list[AgentWarning] = []
        inspector = self._source_inspector(handler, dataset_path, filemanager, warnings)
        parser = inspector.parser(warn=True)
        return (
            DatasetInspectionContext(
                dataset_path=dataset_path,
                filemanager=filemanager,
                handler=handler,
                parser=parser,
                warnings=tuple(warnings),
            ),
            (),
            tuple(warnings),
        )

    def _source_inspector(
        self,
        handler: DatasetSource,
        dataset_path: Path,
        filemanager: FileManager,
        warnings: list[AgentWarning],
    ) -> DatasetSourceInspector:
        return DatasetSourceInspector(
            handler=handler,
            dataset_path=dataset_path,
            filemanager=filemanager,
            path_config=self._path_planning_config(),
            metadata_access=self._metadata_access,
            warnings=warnings,
        )

    def _resolve_dataset_path(
        self, dataset_path: str
    ) -> tuple[Path | None, tuple[AgentError, ...]]:
        try:
            resolved_path = self.resolve_readable_path(dataset_path)
            if not resolved_path.is_dir():
                return None, (
                    AgentError(
                        code=DatasetInspectionIssueCode.PATH_NOT_DIRECTORY.value,
                        message=f"Dataset path is not a directory: {resolved_path}",
                        hint=DatasetInspectionText.DIRECTORY_HINT,
                        path=str(resolved_path),
                    ),
                )
        except AgentPathPolicyError as exc:
            return None, (
                AgentError.from_exception(
                    DatasetInspectionIssueCode.PATH_POLICY_REJECTED.value,
                    exc,
                    hint=DatasetInspectionText.LOCAL_PATH_HINT,
                    path=dataset_path,
                ),
            )
        return resolved_path, ()

    def file_inventory(
        self,
        context: DatasetInspectionContext,
        *,
        kind: type[DatasetFileSelection],
    ) -> tuple[DatasetFileInventory, tuple[AgentWarning, ...]]:
        """Build a file inventory from an already resolved dataset context."""
        warnings = list(context.warnings)
        inspector = self._source_inspector(
            context.handler,
            context.dataset_path,
            context.filemanager,
            warnings,
        )
        inventory = inspector.file_inventory(context.parser, kind)
        return inventory, tuple(warnings)

    def result_directory_inventory(self, directory: Path) -> DatasetFileInventory:
        """Admit persisted files once for both inspection and viewer reopening."""

        result_path = self._path_policy.assert_readable(directory)
        if not result_path.is_dir():
            raise ValueError(f"Result path is not a directory: {result_path}")
        return DatasetFileInventory.from_inventories(
            image_inventory=DatasetImageInventory.empty(result_path),
            result_inventory=DatasetResultFileInventory.from_directory_files(
                dataset_root=result_path,
                result_directory=AnalysisResultDirectory(
                    subdirectory_name=result_path.name,
                    path=result_path,
                ),
                file_paths=self._path_policy.iter_readable_files(result_path),
            ),
        )

    def _path_planning_config(self) -> PathPlanningConfig:
        return self._path_config_provider.path_planning_config()

    @staticmethod
    def _handler_detection_failed_warning(
        handler_error: Exception,
    ) -> AgentWarning:
        return AgentWarning(
            code=DatasetInspectionIssueCode.HANDLER_DETECTION_FAILED.value,
            message=(
                "Source handler detection failed, but persisted analysis "
                "result artifacts were found."
            ),
            hint=str(handler_error),
        )

    @staticmethod
    def _has_disk_image_files(
        filemanager: FileManager,
        dataset_path: Path,
    ) -> bool | None:
        try:
            return bool(
                filemanager.list_image_files(
                    dataset_path,
                    Backend.DISK.value,
                    recursive=True,
                )
            )
        except _DATASET_METADATA_ERRORS:
            return None

    @staticmethod
    def _available_handler_types() -> tuple[str, ...]:
        return tuple(sorted(DatasetSource.__registry__))

    @staticmethod
    def _create_handler(
        request: LocalDatasetTarget,
        dataset_path: Path,
        filemanager: FileManager,
    ) -> DatasetSource:
        EndpointStartupStatus(
            EndpointStartupPhase.PREPARING_CAPABILITIES,
            "Preparing dataset source handler and reader runtime",
        ).publish()
        handler = DatasetSourceChoice.named(request.source_format).open(
            dataset_path,
            filemanager=filemanager,
            pattern_format=request.pattern_format,
        )
        EndpointStartupStatus(
            EndpointStartupPhase.PREPARING_CAPABILITIES,
            "Dataset source handler ready",
        ).publish()
        return handler

    @staticmethod
    def _sampled_image_records(
        inventory: DatasetImageInventory,
        max_sample_files: int,
    ) -> tuple[DatasetInspectionImageRecordSummary, ...]:
        bounded_limit = max(int(max_sample_files), DatasetInspectionDefaults.MIN_BOUND)
        return tuple(
            DatasetInspectionImageRecordSummary(
                virtual_path=record.virtual_path,
                full_virtual_path=record.full_virtual_path,
                source_path=record.source_path,
                metadata=dict(record.metadata),
            )
            for record in inventory.records[:bounded_limit]
        )

    @classmethod
    def _result_file_summary(
        cls,
        inventory: DatasetResultFileInventory,
        max_sample_files: int,
    ) -> DatasetInspectionResultFileSummary:
        bounded_limit = max(int(max_sample_files), DatasetInspectionDefaults.MIN_BOUND)
        sampled_records = tuple(
            DatasetInspectionResultFileRecordSummary(
                relative_path=record.relative_path,
                full_path=record.full_path,
                file_format=cast(str, record.file_format.name),
                metadata=dict(record.metadata),
                preview=cls._result_file_preview(record),
            )
            for record in inventory.records[:bounded_limit]
        )
        sampled_files = tuple(record.relative_path for record in sampled_records)
        return DatasetInspectionResultFileSummary(
            count=len(inventory.records),
            scanned_file_count=inventory.scanned_file_count,
            sampled_files=sampled_files,
            sampled_records=sampled_records,
            truncated_file_count=max(0, len(inventory.records) - bounded_limit),
        )

    @staticmethod
    def _result_file_preview(
        record: DatasetResultFileRecord,
    ) -> DatasetInspectionResultFilePreview | None:
        preview = DatasetResultFilePreviewReader.preview(record)
        if preview is None:
            return None
        return DatasetInspectionResultFilePreview.from_preview(preview)
