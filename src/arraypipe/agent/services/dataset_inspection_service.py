"""Read-only dataset folder inspection service for ArrayPipe agents."""

from __future__ import annotations

from pathlib import Path

from arraypipe.agent.capability_transport import tool_name
from arraypipe.agent.dto.common import SCHEMA_VERSION
from arraypipe.agent.path_policy import AgentPathPolicy, AgentPathPolicyError
from arraypipe.config.pipeline_config import PathPlanningConfig
from arraypipe.dataset_sources.source import DatasetSourceChoice
from polystore.base import ImageSamplingRequest
from zmqruntime.startup import EndpointStartupPhase, EndpointStartupStatus

from formbridge.contracts import AgentError, AgentWarning
from python_introspect import JsonObject
from arraypipe.agent.dto.dataset_inspection import (
    DatasetFileQueryRequest,
    DatasetFileQueryResult,
    DatasetImageSampleRequest,
    DatasetImageSampleResult,
    DatasetPathInspectionRequest,
    DatasetPathInspectionResult,
)
from arraypipe.agent.dto.dataset_inspection_summary import (
    DatasetInspectionBounds,
    DatasetInspectionConfidence,
    DatasetInspectionDefaults,
    DatasetInspectionImageFileSummary,
    DatasetInspectionImageRecordSummary,
    DatasetInspectionIssueCode,
    DatasetInspectionResultFilePreview,
    DatasetInspectionResultFileRecordSummary,
    DatasetInspectionResultFileSummary,
    DatasetInspectionStatus,
)
from arraypipe.agent.services.dataset_inspection_advice_policy import (
    DatasetInspectionHandlerCandidateProjection,
    DatasetInspectionWorkflowAdvicePolicy,
)
from arraypipe.agent.services.dataset_inspection_components import (
    _DATASET_METADATA_ERRORS,
    DatasetInspectionBackendProjection,
    DatasetInspectionComponentCollection,
    DatasetInspectionComponentMetadataAccess,
    DatasetInspectionComponentSummaryBuilder,
)
from arraypipe.agent.services.dataset_inspection_filename_parser import (
    DatasetInspectionFilenameParser,
    DatasetInspectionFileQueryProjection,
)
from arraypipe.agent.services.dataset_inspection_policies import (
    DatasetInspectionContext,
    DatasetInspectionFileManagerFactory,
    DatasetInspectionParseCoverage,
    DatasetInspectionPathPlanningConfigProvider,
    DatasetInspectionStatusPolicy,
    DatasetInspectionText,
    DatasetInspectionWorkspacePreparationPolicy,
)
from polystore.constants import Backend

_DATASET_INSPECTION_ERRORS: tuple[type[Exception], ...] = (
    AgentPathPolicyError,
    OSError,
    LookupError,
    ValueError,
    TypeError,
    RuntimeError,
)
from arraypipe.dataset_sources.file_inventory import (
    AllFileSelection,
    DatasetFileInventoryQuery,
    DatasetFileKind,
    DatasetFileSelection,
    ImageFileSelection,
)
from arraypipe.dataset_sources.file_records import DatasetResultFileRecord
from arraypipe.dataset_sources.image_inventory import (
    DatasetFileInventory,
    DatasetImageInventory,
)
from arraypipe.dataset_sources.image_sampler import DatasetImageSampler
from arraypipe.dataset_sources.result_file_inventory import DatasetResultFileInventory
from arraypipe.dataset_sources.result_preview import DatasetResultFilePreviewReader
from arraypipe.dataset_sources.source import DatasetSource
from arraypipe.dataset_sources.filename_parser import FilenameParser
from arraypipe.dataset_sources.metadata_component_values import AnalysisResultDirectory

from polystore.filemanager import FileManager


class DatasetInspectionService:
    """Read local dataset folders through registered dataset source handlers."""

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
        self._filename_parser = DatasetInspectionFilenameParser()
        self._component_builder = DatasetInspectionComponentSummaryBuilder()
        self._status_policy = DatasetInspectionStatusPolicy()
        self._preparation_policy = DatasetInspectionWorkspacePreparationPolicy()
        self._workflow_advice_policy = DatasetInspectionWorkflowAdvicePolicy()

    def inspect(
        self,
        request: DatasetPathInspectionRequest,
    ) -> DatasetPathInspectionResult:
        return self._inspect(request)

    def query_files(
        self,
        request: DatasetFileQueryRequest,
    ) -> DatasetFileQueryResult:
        return self._query_files(request)

    def sample_image(
        self,
        request: DatasetImageSampleRequest,
    ) -> DatasetImageSampleResult:
        return self._sample_image(request)

    def open_context(
        self,
        request: DatasetPathInspectionRequest,
    ) -> tuple[
        DatasetInspectionContext | None, tuple[AgentError, ...], tuple[AgentWarning, ...]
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
        DatasetInspectionContext | None, tuple[AgentError, ...], tuple[AgentWarning, ...]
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
        parser = self._parser(handler, warnings, warn=True)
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
        inventory = self._plate_file_inventory_for_query(
            context.handler,
            context.dataset_path,
            context.parser,
            context.filemanager,
            kind,
            warnings,
        )
        return inventory, tuple(warnings)

    def _query_files(
        self,
        request: DatasetFileQueryRequest,
    ) -> DatasetFileQueryResult:
        try:
            dataset_path = self._path_policy.assert_readable(request.dataset_path)
            if not dataset_path.is_dir():
                return self._query_files_error(
                    request,
                    AgentError(
                        code=DatasetInspectionIssueCode.PATH_NOT_DIRECTORY.value,
                        message=f"Dataset path is not a directory: {dataset_path}",
                        hint=DatasetInspectionText.DIRECTORY_HINT,
                        path=str(dataset_path),
                    ),
                    dataset_path=dataset_path,
                )
        except AgentPathPolicyError as exc:
            return self._query_files_error(
                request,
                AgentError.from_exception(
                    DatasetInspectionIssueCode.PATH_POLICY_REJECTED.value,
                    exc,
                    hint=DatasetInspectionText.LOCAL_PATH_HINT,
                    path=request.dataset_path,
                ),
            )

        explicit_result = request.explicit_result_directory_query(self, dataset_path)
        if explicit_result is not None:
            return explicit_result

        query_kind = request.kind
        can_use_result_only = self._can_use_result_only_fallback(request)
        if can_use_result_only and query_kind.only(DatasetFileKind.RESULT):
            result_only = self._result_only_query_files(
                request=request,
                dataset_path=dataset_path,
            )
            if result_only is not None and result_only.total_count:
                return result_only

        filemanager = self._filemanager_factory.create()
        if can_use_result_only and query_kind.only(DatasetFileKind.IMAGE):
            result_only = self._result_only_query_files(
                request=request,
                dataset_path=dataset_path,
            )
            if (
                result_only is not None
                and self._has_disk_image_files(filemanager, dataset_path) is False
            ):
                return result_only

        try:
            handler = self._create_handler(
                DatasetPathInspectionRequest(
                    dataset_path=str(dataset_path),
                    source_format=request.source_format,
                    pattern_format=request.pattern_format,
                ),
                dataset_path,
                filemanager,
            )
        except _DATASET_INSPECTION_ERRORS as exc:
            if query_kind.admits(DatasetFileKind.RESULT):
                result_only = self._result_only_query_files(
                    request=request,
                    dataset_path=dataset_path,
                    initial_warnings=(self._handler_detection_failed_warning(exc),),
                )
                if result_only is not None:
                    return result_only
            return self._query_files_error(
                request,
                AgentError.from_exception(
                    DatasetInspectionIssueCode.HANDLER_DETECTION_FAILED.value,
                    exc,
                    hint=DatasetInspectionText.HANDLER_HINT,
                    path=str(dataset_path),
                ),
                dataset_path=dataset_path,
            )

        warnings: list[AgentWarning] = []
        parser = self._parser(
            handler,
            warnings,
            warn=query_kind.admits(DatasetFileKind.IMAGE) or bool(request.component_filters),
        )
        file_inventory = self._plate_file_inventory_for_query(
            handler,
            dataset_path,
            parser,
            filemanager,
            query_kind,
            warnings,
        )
        return self._query_files_from_inventory(
            request=request,
            dataset_path=dataset_path,
            file_inventory=file_inventory,
            detected_source_format=handler.source_name,
            handler_class=type(handler).__name__,
            parser_class=None if parser is None else type(parser).__name__,
            warnings=tuple(warnings),
        )

    @staticmethod
    def _can_use_result_only_fallback(request: DatasetFileQueryRequest) -> bool:
        return (
            request.detects_source_format
            and request.pattern_format is None
            and not request.component_filters
        )

    def _query_explicit_result_directory(
        self,
        request: DatasetFileQueryRequest,
        dataset_path: Path,
    ) -> DatasetFileQueryResult:
        """Read persisted files without inventing a source format identity."""
        query_kind = request.kind
        if not query_kind.only(DatasetFileKind.RESULT) or bool(request.component_filters):
            return self._query_files_error(
                request,
                AgentError(
                    code="plate_result_directory_selection_invalid",
                    message=(
                        "Explicit result-directory inspection requires kind='result' "
                        "and no acquisition-component filter. Native previews do not "
                        "establish a file's source or writer success."
                    ),
                ),
                dataset_path=dataset_path,
            )

        result_path, errors = self._resolve_dataset_path(request.result_directory)
        if errors:
            return self._query_files_error(
                request,
                errors[0],
                dataset_path=dataset_path,
            )
        if result_path is None:
            raise RuntimeError("Result directory resolution returned no path or error.")
        try:
            file_inventory = self.result_directory_inventory(result_path)
        except AgentPathPolicyError as exc:
            return self._query_files_error(
                request,
                AgentError.from_exception(
                    DatasetInspectionIssueCode.PATH_POLICY_REJECTED.value,
                    exc,
                    path=request.result_directory,
                ),
                dataset_path=dataset_path,
            )
        return self._query_files_from_inventory(
            request=request,
            dataset_path=dataset_path,
            file_inventory=file_inventory,
            detected_source_format=None,
            handler_class=None,
            parser_class=None,
            warnings=(),
        )

    def result_directory_inventory(self, directory: Path) -> DatasetFileInventory:
        """Admit persisted files once for both inspection and viewer reopening."""

        result_path = self._path_policy.assert_readable(directory)
        if not result_path.is_dir():
            raise ValueError(f"Result path is not a directory: {result_path}")
        return DatasetFileInventory.from_inventories(
            image_inventory=DatasetImageInventory(dataset_root=result_path, records=()),
            result_inventory=DatasetResultFileInventory.from_directory_files(
                dataset_root=result_path,
                result_directory=AnalysisResultDirectory(
                    subdirectory_name=result_path.name,
                    path=result_path,
                ),
                file_paths=self._path_policy.iter_readable_files(result_path),
            ),
        )

    @staticmethod
    def _query_files_from_inventory(
        *,
        request: DatasetFileQueryRequest,
        dataset_path: Path,
        file_inventory: DatasetFileInventory,
        detected_source_format: str | None,
        handler_class: str | None,
        parser_class: str | None,
        warnings: tuple[AgentWarning, ...],
    ) -> DatasetFileQueryResult:
        query_result = file_inventory.query_files(
            DatasetFileInventoryQuery(
                kinds=request.kind.kinds,
                path_contains=request.path_contains,
                component_filters=request.component_filters,
                offset=request.offset,
                limit=request.limit,
            )
        )
        return DatasetFileQueryResult(
            schema_version=SCHEMA_VERSION,
            dataset_path=str(dataset_path),
            result_directory=(
                request.for_request_query_files_from_inventory(file_inventory)
            ),
            requested_source_format=request.source_format,
            detected_source_format=detected_source_format,
            handler_class=handler_class,
            parser_class=parser_class,
            total_count=query_result.total_count,
            returned_count=len(query_result.records),
            offset=query_result.offset,
            limit=query_result.limit,
            truncated_count=query_result.truncated_count,
            records=tuple(
                DatasetInspectionFileQueryProjection.record(
                    record,
                    include_preview=request.include_previews,
                    max_preview_lines=request.max_preview_lines,
                    max_preview_bytes=request.max_preview_bytes,
                )
                for record in query_result.records
            ),
            warnings=warnings,
        )

    def _sample_image(
        self,
        request: DatasetImageSampleRequest,
    ) -> DatasetImageSampleResult:
        try:
            dataset_path = self._path_policy.assert_readable(request.dataset_path)
            if not dataset_path.is_dir():
                return self._sample_image_error(
                    request,
                    AgentError(
                        code=DatasetInspectionIssueCode.PATH_NOT_DIRECTORY.value,
                        message=f"Dataset path is not a directory: {dataset_path}",
                        hint=DatasetInspectionText.DIRECTORY_HINT,
                        path=str(dataset_path),
                    ),
                    dataset_path=dataset_path,
                )
        except AgentPathPolicyError as exc:
            return self._sample_image_error(
                request,
                AgentError.from_exception(
                    DatasetInspectionIssueCode.PATH_POLICY_REJECTED.value,
                    exc,
                    hint=DatasetInspectionText.LOCAL_PATH_HINT,
                    path=request.dataset_path,
                ),
            )

        filemanager = self._filemanager_factory.create()
        try:
            handler = self._create_handler(
                DatasetPathInspectionRequest(
                    dataset_path=str(dataset_path),
                    source_format=request.source_format,
                    pattern_format=request.pattern_format,
                ),
                dataset_path,
                filemanager,
            )
            warnings: list[AgentWarning] = []
            parser = self._parser(handler, warnings, warn=False)
            inventory = self._plate_file_inventory_for_query(
                handler,
                dataset_path,
                parser,
                filemanager,
                ImageFileSelection,
                warnings,
            )
            record = inventory.image_inventory.require_record(request.image_path)
            source_path = self._path_policy.assert_readable(record.source_path)
            sample = DatasetImageSampler.from_storage_sample(
                record,
                record.sample(
                    filemanager,
                    dataset_root=handler.metadata_handler.at(dataset_path).source_workspace_root(),
                    request=ImageSamplingRequest(
                        origin_yx=(request.y, request.x),
                        shape_yx=(request.height, request.width),
                        resolution_index=request.resolution_index,
                        max_auto_resolution_size=request.max_auto_resolution_size,
                    ),
                ),
                include_array_values=request.include_array_values,
                max_array_elements=request.max_array_elements,
            )
        except _DATASET_INSPECTION_ERRORS as exc:
            return self._sample_image_error(
                request,
                AgentError.from_exception(
                    "plate_image_sample_failed",
                    exc,
                    hint=(
                        f"Use {tool_name('inspect_dataset_path')} to list virtual image "
                        f"names, then pass one to {tool_name('sample_dataset_image')}."
                    ),
                    path=request.dataset_path,
                ),
                dataset_path=dataset_path,
            )

        return DatasetImageSampleResult(
            schema_version=SCHEMA_VERSION,
            dataset_path=str(dataset_path),
            requested_image_path=request.image_path,
            virtual_path=record.virtual_path,
            full_virtual_path=record.full_virtual_path,
            source_path=str(source_path),
            source_metadata=dict(record.metadata),
            shape=sample.shape,
            resolution_shape=sample.resolution_shape,
            dtype=sample.dtype,
            minimum=sample.minimum,
            maximum=sample.maximum,
            mean=sample.mean,
            requested_resolution_index=request.resolution_index,
            selected_resolution_index=sample.selected_resolution_index,
            resolution_count=sample.resolution_count,
            downsample_yx=sample.downsample_yx,
            statistics_scope=sample.statistics_scope,
            sample_origin_yx=sample.sample_origin_yx,
            sample_shape=sample.sample_shape,
            sample_included=sample.sample_included,
            sample_values=sample.sample_values,
            sample_omitted_reason=sample.sample_omitted_reason,
            warnings=tuple(warnings),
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

    def _result_only_query_files(
        self,
        *,
        request: DatasetFileQueryRequest,
        dataset_path: Path,
        initial_warnings: tuple[AgentWarning, ...] = (),
    ) -> DatasetFileQueryResult | None:
        result_inventory = DatasetResultFileInventory.from_configured_output_root(
            dataset_root=dataset_path,
            path_config=self._path_planning_config(),
        )
        if not result_inventory.records:
            return None

        warnings: list[AgentWarning] = list(initial_warnings)
        query_kind = request.kind
        if query_kind.only(DatasetFileKind.IMAGE):
            warnings.append(
                AgentWarning(
                    code=DatasetInspectionIssueCode.RESULT_FILES_AVAILABLE.value,
                    message=(
                        "No image records were discoverable, but "
                        f"{len(result_inventory.records)} analysis result "
                        "artifact(s) were found."
                    ),
                    hint=DatasetInspectionText.RESULT_FILES_AVAILABLE_HINT,
                )
            )
        file_inventory = DatasetFileInventory.from_inventories(
            DatasetImageInventory(dataset_root=dataset_path, records=()),
            result_inventory,
        )
        return DatasetInspectionService._query_files_from_inventory(
            request=request,
            dataset_path=dataset_path,
            file_inventory=file_inventory,
            detected_source_format=None,
            handler_class=None,
            parser_class=None,
            warnings=tuple(warnings),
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
    def _query_files_error(
        request: DatasetFileQueryRequest,
        error: AgentError,
        *,
        dataset_path: Path | None = None,
    ) -> DatasetFileQueryResult:
        return DatasetFileQueryResult(
            schema_version=SCHEMA_VERSION,
            dataset_path=(
                str(dataset_path) if dataset_path is not None else request.dataset_path
            ),
            requested_source_format=request.source_format,
            errors=(error,),
        )

    def _inspect(
        self,
        request: DatasetPathInspectionRequest,
    ) -> DatasetPathInspectionResult:
        bounds = request.bounds.normalized()
        available_types = self._available_handler_types()
        try:
            dataset_path = self._path_policy.assert_readable(request.dataset_path)
            if not dataset_path.is_dir():
                return self._error_result(
                    request=request,
                    available_types=available_types,
                    error=AgentError(
                        code=DatasetInspectionIssueCode.PATH_NOT_DIRECTORY.value,
                        message=f"Dataset path is not a directory: {dataset_path}",
                        hint=DatasetInspectionText.DIRECTORY_HINT,
                        path=str(dataset_path),
                    ),
                )
        except AgentPathPolicyError as exc:
            return self._error_result(
                request=request,
                available_types=available_types,
                error=AgentError.from_exception(
                    DatasetInspectionIssueCode.PATH_POLICY_REJECTED.value,
                    exc,
                    hint=DatasetInspectionText.LOCAL_PATH_HINT,
                    path=request.dataset_path,
                ),
            )

        filemanager = self._filemanager_factory.create()
        result_only = request.result_only_auto_detection(
            self,
            available_types=available_types,
            dataset_path=dataset_path,
            bounds=bounds,
        )
        if (
            result_only is not None
            and self._has_disk_image_files(filemanager, dataset_path) is False
        ):
            return result_only

        try:
            handler = self._create_handler(request, dataset_path, filemanager)
        except _DATASET_INSPECTION_ERRORS as exc:
            result_only = self._result_only_inspection(
                request=request,
                available_types=available_types,
                dataset_path=dataset_path,
                initial_warnings=(self._handler_detection_failed_warning(exc),),
                bounds=bounds,
            )
            if result_only is not None:
                return result_only
            return self._error_result(
                request=request,
                available_types=available_types,
                error=AgentError.from_exception(
                    DatasetInspectionIssueCode.HANDLER_DETECTION_FAILED.value,
                    exc,
                    hint=DatasetInspectionText.HANDLER_HINT,
                    path=str(dataset_path),
                ),
                dataset_path=dataset_path,
            )

        warnings: list[AgentWarning] = []
        metadata_file_path = self._metadata_file_path(handler, dataset_path, warnings)
        grid_dimensions = self._grid_dimensions(handler, dataset_path, warnings)
        pixel_size = self._pixel_size(handler, dataset_path, warnings)
        available_backends = self._available_backends(handler, dataset_path, warnings)
        parser = self._parser(handler, warnings)
        file_inventory = self._plate_file_inventory_for_query(
            handler,
            dataset_path,
            parser,
            filemanager,
            AllFileSelection,
            warnings,
            warn_on_recovered_listing_failure=True,
        )
        image_files = tuple(
            record.virtual_path for record in file_inventory.image_records
        )
        if parser is None:
            parsed = self._filename_parser.skipped(image_files)
            warnings.append(
                AgentWarning(
                    code=DatasetInspectionIssueCode.PARSER_UNAVAILABLE.value,
                    message=DatasetInspectionText.PARSER_HINT,
                    hint=DatasetInspectionText.PARSER_HINT,
                )
            )
        else:
            parsed = self._filename_parser.parse(
                parser=handler,
                image_files=image_files,
                bounds=bounds,
            )
        if parsed.summary.skipped_file_count:
            warnings.append(
                AgentWarning(
                    code=DatasetInspectionIssueCode.PARSE_LIMIT_REACHED.value,
                    message=(
                        f"Parsed {parsed.summary.attempted_file_count} of "
                        f"{len(image_files)} image files."
                    ),
                    hint=DatasetInspectionText.PARSE_LIMIT_HINT,
                )
            )
        if parsed.summary.failed_file_count:
            warnings.append(
                AgentWarning(
                    code=DatasetInspectionIssueCode.PARSE_FAILURES.value,
                    message=(
                        f"{parsed.summary.failed_file_count} image filenames "
                        "could not be parsed by the selected handler."
                    ),
                )
            )
        parse_coverage = DatasetInspectionParseCoverage.from_summary(parsed.summary)
        if parse_coverage.is_low:
            warnings.append(
                AgentWarning(
                    code=DatasetInspectionIssueCode.LOW_PARSE_COVERAGE.value,
                    message=(
                        f"Only {parse_coverage.parsed_file_count} of "
                        f"{parse_coverage.attempted_file_count} image filenames "
                        f"parsed ({parse_coverage.percent:.1f}%)."
                    ),
                    hint=DatasetInspectionText.LOW_PARSE_COVERAGE_HINT,
                )
            )
        if not image_files:
            warnings.append(
                AgentWarning(
                    code=DatasetInspectionIssueCode.NO_IMAGE_FILES.value,
                    message="No image files were reported by the selected handler.",
                    hint=DatasetInspectionText.NO_IMAGES_HINT,
                )
            )

        metadata_values = self._metadata_values(handler, dataset_path, warnings)
        source_diagnostics = self._source_diagnostics(
            handler,
            dataset_path,
            warnings,
        )
        components = self._component_builder.build(
            metadata_values=metadata_values,
            parsed_values=parsed.components,
            bounds=bounds,
        )
        image_summary = DatasetInspectionImageFileSummary(
            count=len(image_files),
            sampled_files=bounds.sample_strings(image_files, bounds.max_sample_files),
            sampled_records=self._sampled_image_records(
                file_inventory.image_inventory,
                bounds.max_sample_files,
            ),
            truncated_file_count=max(0, len(image_files) - bounds.max_sample_files),
        )
        result_summary = self._result_file_summary(
            file_inventory.result_inventory,
            bounds.max_sample_files,
        )
        format_specific_candidates = (
            DatasetInspectionHandlerCandidateProjection.candidates(
                requested_source_format=request.source_format,
                selected_handler=handler,
                dataset_path=dataset_path,
                filemanager=filemanager,
                max_files_to_parse=bounds.max_files_to_parse,
            )
        )
        if format_specific_candidates:
            candidate_names = ", ".join(
                candidate.source_format for candidate in format_specific_candidates
            )
            supports_partial = all(
                DatasetInspectionHandlerCandidateProjection.supports_explicit_incomplete_export(
                    candidate
                )
                for candidate in format_specific_candidates
            )
            warnings.append(
                AgentWarning(
                    code=DatasetInspectionIssueCode.PROBABLE_NATIVE_HANDLER.value,
                    message=(
                        "A registered format-specific parser recognized every "
                        "tested source filename under its expected layout: "
                        f"{candidate_names}."
                    ),
                    hint=(
                        (
                            "Inspect format_specific_handler_candidates and choose "
                            "between a complete vendor export or explicit partial "
                            "analysis with the native source_format."
                        )
                        if supports_partial
                        else (
                            "The candidate owner requires its complete metadata "
                            "detection contract. Obtain the complete export, or use "
                            "SourceBindingsConfig to declare intentionally loose "
                            "ordinary image files without selecting the native handler."
                        )
                    ),
                )
            )
        errors: tuple[AgentError, ...] = ()
        warnings_tuple = tuple(warnings)
        detected_type = handler.source_name
        status = self._status_policy.status(
            errors=errors,
            warnings=warnings_tuple,
        )
        confidence = self._status_policy.confidence(
            errors=errors,
            image_file_count=len(image_files),
            parse_coverage=parse_coverage,
        )

        return DatasetPathInspectionResult(
            schema_version=SCHEMA_VERSION,
            dataset_path=str(dataset_path),
            requested_source_format=request.source_format,
            status=status,
            confidence=confidence,
            available_source_formats=available_types,
            detected_source_format=detected_type,
            handler_class=type(handler).__name__,
            parser_class=None if parser is None else type(parser).__name__,
            metadata_handler_class=type(handler.metadata_handler).__name__,
            root_dir=handler.root_dir,
            compatible_backends=DatasetInspectionBackendProjection.names(
                handler.compatible_backends,
            ),
            available_backends=available_backends,
            metadata_file_path=metadata_file_path,
            grid_dimensions=grid_dimensions,
            pixel_size=pixel_size,
            image_files=image_summary,
            result_files=result_summary,
            parse_summary=parsed.summary,
            components=components,
            source_diagnostics=source_diagnostics,
            format_specific_handler_candidates=format_specific_candidates,
            workspace_preparation=self._preparation_policy.for_source(
                detected_type
            ),
            workflow_advice=self._workflow_advice_policy.for_handler(
                handler,
                format_specific_candidates=format_specific_candidates,
                requested_source_format=request.source_format,
            ),
            errors=errors,
            warnings=warnings_tuple,
        )

    def _result_only_inspection(
        self,
        *,
        request: DatasetPathInspectionRequest,
        available_types: tuple[str, ...],
        dataset_path: Path,
        bounds: DatasetInspectionBounds,
        initial_warnings: tuple[AgentWarning, ...] = (),
    ) -> DatasetPathInspectionResult | None:
        result_inventory = DatasetResultFileInventory.from_configured_output_root(
            dataset_root=dataset_path,
            path_config=self._path_planning_config(),
        )
        if not result_inventory.records:
            return None

        warnings: list[AgentWarning] = [
            *initial_warnings,
            AgentWarning(
                code=DatasetInspectionIssueCode.RESULT_FILES_AVAILABLE.value,
                message=(
                    "This root has analysis result artifacts but no inspectable "
                    "image inventory."
                ),
                hint=DatasetInspectionText.RESULT_FILES_AVAILABLE_HINT,
            ),
        ]
        return DatasetPathInspectionResult(
            schema_version=SCHEMA_VERSION,
            dataset_path=str(dataset_path),
            requested_source_format=request.source_format,
            status=DatasetInspectionStatus.PARTIAL,
            confidence=DatasetInspectionConfidence.NONE,
            available_source_formats=available_types,
            result_files=DatasetInspectionService._result_file_summary(
                result_inventory,
                bounds.max_sample_files,
            ),
            workflow_advice=self._workflow_advice_policy.unresolved(),
            warnings=tuple(warnings),
        )

    @staticmethod
    def _available_handler_types() -> tuple[str, ...]:

        return tuple(sorted(DatasetSource.__registry__))

    @staticmethod
    def _create_handler(
        request: DatasetPathInspectionRequest,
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
    def _metadata_file_path(
        handler: DatasetSource,
        dataset_path: Path,
        warnings: list[AgentWarning],
    ) -> str | None:
        try:
            metadata_path = handler.metadata_handler.at(dataset_path).find_metadata_file()
            return str(metadata_path)
        except _DATASET_METADATA_ERRORS as exc:
            warnings.append(
                AgentWarning(
                    code=DatasetInspectionIssueCode.METADATA_FILE_UNAVAILABLE.value,
                    message=str(exc),
                )
            )
            return None

    @staticmethod
    def _grid_dimensions(
        handler: DatasetSource,
        dataset_path: Path,
        warnings: list[AgentWarning],
    ) -> tuple[int, int] | None:
        try:
            mh = handler.metadata_handler
            dims = mh.handle_grid_dimensions(dataset_path)
            return (int(dims[0]), int(dims[1]))
        except _DATASET_METADATA_ERRORS as exc:
            warnings.append(
                AgentWarning(
                    code=DatasetInspectionIssueCode.GRID_DIMENSIONS_UNAVAILABLE.value,
                    message=str(exc),
                )
            )
            return None

    @staticmethod
    def _pixel_size(
        handler: DatasetSource,
        dataset_path: Path,
        warnings: list[AgentWarning],
    ) -> float | None:
        try:
            mh = handler.metadata_handler
            return mh.handle_pixel_size(dataset_path)
        except _DATASET_METADATA_ERRORS as exc:
            warnings.append(
                AgentWarning(
                    code=DatasetInspectionIssueCode.PIXEL_SIZE_UNAVAILABLE.value,
                    message=str(exc),
                )
            )
            return None

    @staticmethod
    def _available_backends(
        handler: DatasetSource,
        dataset_path: Path,
        warnings: list[AgentWarning],
    ) -> tuple[str, ...]:
        try:
            return DatasetInspectionBackendProjection.names(
                handler.available_backends(dataset_path)
            )
        except _DATASET_METADATA_ERRORS as exc:
            warnings.append(
                AgentWarning(
                    code=DatasetInspectionIssueCode.AVAILABLE_BACKENDS_UNAVAILABLE.value,
                    message=str(exc),
                )
            )
            return ()

    def _plate_file_inventory_for_query(
        self,
        handler: DatasetSource,
        dataset_path: Path,
        parser: FilenameParser | None,
        filemanager: FileManager,
        query_kind: type[DatasetFileSelection],
        warnings: list[AgentWarning],
        *,
        warn_on_recovered_listing_failure: bool = False,
    ) -> DatasetFileInventory:
        EndpointStartupStatus(
            EndpointStartupPhase.PREPARING_CAPABILITIES,
            "Reading dataset file inventory and native metadata",
        ).publish()
        image_inventory = DatasetImageInventory(dataset_root=dataset_path, records=())
        if query_kind.admits(DatasetFileKind.IMAGE):
            image_inventory = DatasetInspectionService._image_inventory(
                handler,
                dataset_path,
                filemanager,
                warnings,
            )
        result_inventory = DatasetResultFileInventory(dataset_root=dataset_path, records=())
        if query_kind.admits(DatasetFileKind.RESULT) or not image_inventory.records:
            found_results = self._result_file_inventory(
                handler,
                dataset_path,
                parser,
                warnings,
                warn_on_recovered_listing_failure=warn_on_recovered_listing_failure,
            )
            if query_kind.admits(DatasetFileKind.RESULT):
                result_inventory = found_results
            elif found_results.records:
                warnings.append(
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

    @staticmethod
    def _image_inventory(
        handler: DatasetSource,
        dataset_path: Path,
        filemanager: FileManager,
        warnings: list[AgentWarning],
    ) -> DatasetImageInventory:
        try:
            return DatasetImageInventory.from_read_only_handler(
                dataset_root=dataset_path,
                handler=handler,
                filemanager=filemanager,
            )
        except _DATASET_METADATA_ERRORS as exc:
            warnings.append(
                AgentWarning(
                    code=DatasetInspectionIssueCode.IMAGE_FILE_LISTING_FAILED.value,
                    message=str(exc),
                    hint=DatasetInspectionText.LISTING_HINT,
                )
            )
            return DatasetImageInventory(dataset_root=dataset_path, records=())

    def _result_file_inventory(
        self,
        handler: DatasetSource,
        dataset_path: Path,
        parser: FilenameParser | None,
        warnings: list[AgentWarning],
        *,
        warn_on_recovered_listing_failure: bool = True,
    ) -> DatasetResultFileInventory:
        records_by_path: dict[str, DatasetResultFileRecord] = {}
        scanned_file_count = 0
        try:
            handler_inventory = (
                DatasetResultFileInventory.from_handler_and_configured_output_root(
                    dataset_root=dataset_path,
                    metadata_handler=handler.metadata_handler,
                    parser=parser,
                    path_config=self._path_planning_config(),
                )
            )
            scanned_file_count += handler_inventory.scanned_file_count
            records_by_path.update(
                (record.full_path, record) for record in handler_inventory.records
            )
        except _DATASET_METADATA_ERRORS as exc:
            output_inventory = DatasetResultFileInventory.from_configured_output_root(
                dataset_root=dataset_path,
                path_config=self._path_planning_config(),
                parser=parser,
            )
            if warn_on_recovered_listing_failure or not output_inventory.records:
                warnings.append(
                    AgentWarning(
                        code=DatasetInspectionIssueCode.RESULT_FILE_LISTING_FAILED.value,
                        message=str(exc),
                        hint=(
                            "The selected handler declared result directories that "
                            "could not be scanned read-only."
                        ),
                    )
                )
            scanned_file_count += output_inventory.scanned_file_count
            records_by_path.update(
                (record.full_path, record) for record in output_inventory.records
            )
        return DatasetResultFileInventory(
            dataset_root=dataset_path,
            records=tuple(
                sorted(
                    records_by_path.values(), key=lambda record: record.relative_path
                )
            ),
            scanned_file_count=scanned_file_count,
        )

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

    @staticmethod
    def _result_file_summary(
        inventory: DatasetResultFileInventory,
        max_sample_files: int,
    ) -> DatasetInspectionResultFileSummary:
        bounded_limit = max(int(max_sample_files), DatasetInspectionDefaults.MIN_BOUND)
        sampled_records = tuple(
            DatasetInspectionResultFileRecordSummary(
                relative_path=record.relative_path,
                full_path=record.full_path,
                file_format=record.file_format.name,
                metadata=dict(record.metadata),
                preview=DatasetInspectionService._result_file_preview(record),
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
        return DatasetInspectionResultFilePreview(
            text_lines=preview.text_lines,
            csv_columns=preview.csv_columns,
            csv_rows=tuple(dict(row) for row in preview.csv_rows),
            roi_count=preview.roi_count,
            roi_member_count=preview.roi_member_count,
            roi_duplicate_member_count=preview.roi_duplicate_member_count,
            roi_area_min=preview.roi_area_min,
            roi_area_max=preview.roi_area_max,
            roi_area_mean=preview.roi_area_mean,
            roi_examples=tuple(dict(row) for row in preview.roi_examples),
            truncated=preview.truncated,
            omitted_reason=preview.omitted_reason,
        )

    @staticmethod
    def _parser(
        handler: DatasetSource,
        warnings: list[AgentWarning],
        *,
        warn: bool = True,
    ) -> FilenameParser | None:
        try:
            return handler.parser
        except _DATASET_METADATA_ERRORS as exc:
            if warn:
                warnings.append(
                    AgentWarning(
                        code=DatasetInspectionIssueCode.PARSER_UNAVAILABLE.value,
                        message=str(exc),
                        hint=DatasetInspectionText.PARSER_HINT,
                    )
                )
            return None

    def _metadata_values(
        self,
        handler: DatasetSource,
        dataset_path: Path,
        warnings: list[AgentWarning],
    ) -> DatasetInspectionComponentCollection:
        try:
            return self._metadata_access.collect(handler.metadata_handler, dataset_path)
        except _DATASET_METADATA_ERRORS as exc:
            warnings.append(
                AgentWarning(
                    code=DatasetInspectionIssueCode.METADATA_FILE_UNAVAILABLE.value,
                    message=str(exc),
                )
            )
            return DatasetInspectionComponentCollection.empty()

    @staticmethod
    def _source_diagnostics(
        handler: DatasetSource,
        dataset_path: Path,
        warnings: list[AgentWarning],
    ) -> tuple[JsonObject, ...]:
        """Read structured diagnostics through the metadata-handler owner."""

        try:
            return tuple(
                dict(diagnostic)
                for diagnostic in handler.metadata_handler.at(dataset_path).source_diagnostics(
                    )
            )
        except _DATASET_METADATA_ERRORS as exc:
            warnings.append(
                AgentWarning(
                    code=(
                        DatasetInspectionIssueCode.SOURCE_DIAGNOSTICS_UNAVAILABLE.value
                    ),
                    message=str(exc),
                )
            )
            return ()

    def _error_result(
        self,
        *,
        request: DatasetPathInspectionRequest,
        available_types: tuple[str, ...],
        error: AgentError,
        dataset_path: Path | None = None,
    ) -> DatasetPathInspectionResult:
        return DatasetPathInspectionResult(
            schema_version=SCHEMA_VERSION,
            dataset_path=(
                str(dataset_path) if dataset_path is not None else request.dataset_path
            ),
            requested_source_format=request.source_format,
            status=DatasetInspectionStatus.ERROR,
            confidence=DatasetInspectionConfidence.NONE,
            available_source_formats=available_types,
            workflow_advice=self._workflow_advice_policy.unresolved(),
            errors=(error,),
        )

    @staticmethod
    def _sample_image_error(
        request: DatasetImageSampleRequest,
        error: AgentError,
        *,
        dataset_path: Path | None = None,
    ) -> DatasetImageSampleResult:
        return DatasetImageSampleResult(
            schema_version=SCHEMA_VERSION,
            dataset_path=(
                str(dataset_path) if dataset_path is not None else request.dataset_path
            ),
            requested_image_path=request.image_path,
            errors=(error,),
        )
