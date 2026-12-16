"""Read-only dataset folder inspection service for ArrayPipe agents."""

from __future__ import annotations

from pathlib import Path

from formbridge.contracts import AgentError, AgentWarning

from arraypipe.agent.dto.common import SCHEMA_VERSION
from arraypipe.agent.dto.dataset_inspection import (
    DatasetPathInspectionRequest,
    DatasetPathInspectionResult,
)
from arraypipe.agent.dto.dataset_inspection_summary import (
    DatasetInspectionBounds,
    DatasetInspectionConfidence,
    DatasetInspectionImageFileSummary,
    DatasetInspectionIssueCode,
    DatasetInspectionStatus,
    DatasetInspectionWorkflowAdvice,
)
from arraypipe.agent.path_policy import AgentPathPolicyError
from arraypipe.agent.services.dataset_inspection_advice_policy import (
    candidate_supports_explicit_incomplete_export,
    discover_handler_candidates,
    unresolved_workflow_advice,
    workflow_advice_for_handler,
)
from arraypipe.agent.services.dataset_inspection_components import (
    backend_names,
    build_component_summaries,
)
from arraypipe.agent.services.dataset_inspection_core import _DATASET_INSPECTION_ERRORS
from arraypipe.agent.services.dataset_inspection_policies import (
    DatasetInspectionParseCoverage,
    DatasetInspectionText,
    derive_inspection_confidence,
    derive_inspection_status,
    workspace_preparation_for_source,
)
from arraypipe.dataset_sources.file_inventory import AllFileSelection
from arraypipe.source.result_file_inventory import DatasetResultFileInventory
from arraypipe.source.dataset_file_inventory import DatasetFileInventory
from arraypipe.dataset_sources.file_inventory import DatasetFileInventoryQuery
from arraypipe.dataset_sources.file_inventory import DatasetFileKind
from arraypipe.agent.dto.dataset_inspection import DatasetFileQueryRequest
from arraypipe.agent.dto.dataset_inspection import DatasetFileQueryResult
from arraypipe.source.image_inventory import DatasetImageInventory
from arraypipe.agent.dto.dataset_inspection import DatasetImageSampleRequest
from arraypipe.agent.dto.dataset_inspection import DatasetImageSampleResult
from arraypipe.source.image_sampler import dataset_image_sample_from_storage
from arraypipe.agent.services.dataset_inspection_core import DatasetInspectionCoreService
from arraypipe.agent.services.dataset_inspection_filename_parser import (
    parse_dataset_filenames,
    project_file_query_record,
    skipped_parsed_files,
)
from arraypipe.dataset_sources.file_inventory import ImageFileSelection
from polystore.base import ImageSamplingRequest
from arraypipe.agent.capability_transport import tool_name


class DatasetInspectionService(DatasetInspectionCoreService):
    """Read local dataset folders through registered dataset source handlers."""

    def inspect(
        self,
        request: DatasetPathInspectionRequest,
    ) -> DatasetPathInspectionResult:
        return self._inspect(request)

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
        inspector = self._source_inspector(handler, dataset_path, filemanager, warnings)
        metadata_file_path = inspector.metadata_file_path()
        grid_dimensions = inspector.grid_dimensions()
        pixel_size = inspector.pixel_size()
        available_backends = inspector.available_backends()
        parser = inspector.parser()
        file_inventory = inspector.file_inventory(
            parser,
            AllFileSelection,
            warn_on_recovered_listing_failure=True,
        )
        image_files = tuple(
            record.virtual_path for record in file_inventory.image_records
        )
        if parser is None:
            parsed = skipped_parsed_files(image_files)
            warnings.append(
                AgentWarning(
                    code=DatasetInspectionIssueCode.PARSER_UNAVAILABLE.value,
                    message=DatasetInspectionText.PARSER_HINT,
                    hint=DatasetInspectionText.PARSER_HINT,
                )
            )
        else:
            parsed = parse_dataset_filenames(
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

        metadata_values = inspector.metadata_values()
        source_diagnostics = inspector.source_diagnostics()
        components = build_component_summaries(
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
            discover_handler_candidates(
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
                candidate_supports_explicit_incomplete_export(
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
        status = derive_inspection_status(
            errors=errors,
            warnings=warnings_tuple,
        )
        confidence = derive_inspection_confidence(
            errors=errors,
            image_file_count=len(image_files),
            parse_coverage=parse_coverage,
        )

        return self._inspection_result(
            request=request,
            available_types=available_types,
            dataset_path=dataset_path,
            status=status,
            confidence=confidence,
            detected_source_format=detected_type,
            handler_class=type(handler).__name__,
            parser_class=None if parser is None else type(parser).__name__,
            metadata_handler_class=type(handler.metadata_handler).__name__,
            root_dir=handler.root_dir,
            compatible_backends=backend_names(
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
            workspace_preparation=workspace_preparation_for_source(detected_type),
            workflow_advice=workflow_advice_for_handler(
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
        return self._inspection_result(
            request=request,
            available_types=available_types,
            dataset_path=dataset_path,
            status=DatasetInspectionStatus.PARTIAL,
            result_files=self._result_file_summary(
                result_inventory,
                bounds.max_sample_files,
            ),
            warnings=tuple(warnings),
        )

    def _inspection_result(
        self,
        *,
        request: DatasetPathInspectionRequest,
        available_types: tuple[str, ...],
        status: DatasetInspectionStatus,
        dataset_path: Path | None = None,
        confidence: DatasetInspectionConfidence = DatasetInspectionConfidence.NONE,
        workflow_advice: DatasetInspectionWorkflowAdvice | None = None,
        **fields: object,
    ) -> DatasetPathInspectionResult:
        return DatasetPathInspectionResult(
            schema_version=SCHEMA_VERSION,
            dataset_path=(
                str(dataset_path) if dataset_path is not None else request.dataset_path
            ),
            requested_source_format=request.source_format,
            status=status,
            confidence=confidence,
            available_source_formats=available_types,
            workflow_advice=(
                workflow_advice or unresolved_workflow_advice()
            ),
            **fields,  # type: ignore[arg-type]
        )

    def _error_result(
        self,
        *,
        request: DatasetPathInspectionRequest,
        available_types: tuple[str, ...],
        error: AgentError,
        dataset_path: Path | None = None,
    ) -> DatasetPathInspectionResult:
        return self._inspection_result(
            request=request,
            available_types=available_types,
            dataset_path=dataset_path,
            status=DatasetInspectionStatus.ERROR,
            errors=(error,),
        )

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
                project_file_query_record(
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
            sample = dataset_image_sample_from_storage(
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
