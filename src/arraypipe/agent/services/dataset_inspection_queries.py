"""File-query and image-sampling operations for dataset inspection."""

from __future__ import annotations

from pathlib import Path

from formbridge.contracts import AgentError, AgentWarning
from polystore.base import ImageSamplingRequest

from arraypipe.agent.capability_transport import tool_name
from arraypipe.agent.dto.common import SCHEMA_VERSION
from arraypipe.agent.dto.dataset_inspection import (
    DatasetFileQueryRequest,
    DatasetFileQueryResult,
    DatasetImageSampleRequest,
    DatasetImageSampleResult,
)
from arraypipe.agent.dto.dataset_inspection_summary import DatasetInspectionIssueCode
from arraypipe.agent.path_policy import AgentPathPolicyError
from arraypipe.agent.services.dataset_inspection_core import (
    DatasetInspectionCoreService,
    _DATASET_INSPECTION_ERRORS,
)
from arraypipe.agent.services.dataset_inspection_filename_parser import (
    DatasetInspectionFileQueryProjection,
)
from arraypipe.agent.services.dataset_inspection_policies import DatasetInspectionText
from arraypipe.dataset_sources.dataset_file_inventory import DatasetFileInventory
from arraypipe.dataset_sources.file_inventory import (
    DatasetFileInventoryQuery,
    DatasetFileKind,
    ImageFileSelection,
)
from arraypipe.dataset_sources.image_inventory import DatasetImageInventory
from arraypipe.dataset_sources.image_sampler import DatasetImageSampler
from arraypipe.dataset_sources.result_file_inventory import DatasetResultFileInventory


class DatasetInspectionQueryMixin(DatasetInspectionCoreService):
    """Read-only file queries and pixel-region sampling on local dataset roots."""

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
            handler = self._create_handler(request, dataset_path, filemanager)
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
        inspector = self._source_inspector(handler, dataset_path, filemanager, warnings)
        parser = inspector.parser(
            warn=query_kind.admits(DatasetFileKind.IMAGE)
            or bool(request.component_filters),
        )
        file_inventory = inspector.file_inventory(parser, query_kind)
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
        *,
        result_directory: str,
    ) -> DatasetFileQueryResult:
        """Read persisted files without inventing a source format identity."""
        query_kind = request.kind
        if not query_kind.only(DatasetFileKind.RESULT) or bool(
            request.component_filters
        ):
            return self._query_files_error(
                request,
                AgentError(
                    code="dataset_result_directory_selection_invalid",
                    message=(
                        "Explicit result-directory inspection requires kind='result' "
                        "and no acquisition-component filter. Native previews do not "
                        "establish a file's source or writer success."
                    ),
                ),
                dataset_path=dataset_path,
            )

        result_path, errors = self._resolve_dataset_path(result_directory)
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
                    path=result_directory,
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
            DatasetImageInventory.empty(dataset_path),
            result_inventory,
        )
        return self._query_files_from_inventory(
            request=request,
            dataset_path=dataset_path,
            file_inventory=file_inventory,
            detected_source_format=None,
            handler_class=None,
            parser_class=None,
            warnings=tuple(warnings),
        )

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
            handler = self._create_handler(request, dataset_path, filemanager)
            warnings: list[AgentWarning] = []
            inspector = self._source_inspector(
                handler, dataset_path, filemanager, warnings
            )
            parser = inspector.parser(warn=False)
            inventory = inspector.file_inventory(parser, ImageFileSelection)
            record = inventory.image_inventory.require_record(request.image_path)
            source_path = self._path_policy.assert_readable(record.source_path)
            sample = DatasetImageSampler.from_storage_sample(
                record,
                record.sample(
                    filemanager,
                    dataset_root=handler.metadata_handler.at(
                        dataset_path
                    ).source_workspace_root(),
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
                    "dataset_image_sample_failed",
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
