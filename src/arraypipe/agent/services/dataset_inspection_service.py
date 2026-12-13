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
    DatasetInspectionHandlerCandidateProjection,
)
from arraypipe.agent.services.dataset_inspection_components import (
    DatasetInspectionBackendProjection,
)
from arraypipe.agent.services.dataset_inspection_core import _DATASET_INSPECTION_ERRORS
from arraypipe.agent.services.dataset_inspection_policies import (
    DatasetInspectionParseCoverage,
    DatasetInspectionText,
)
from arraypipe.agent.services.dataset_inspection_queries import (
    DatasetInspectionQueryMixin,
)
from arraypipe.dataset_sources.file_inventory import AllFileSelection
from arraypipe.dataset_sources.result_file_inventory import DatasetResultFileInventory


class DatasetInspectionService(DatasetInspectionQueryMixin):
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

        metadata_values = inspector.metadata_values()
        source_diagnostics = inspector.source_diagnostics()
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
            workspace_preparation=self._preparation_policy.for_source(detected_type),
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
                workflow_advice or self._workflow_advice_policy.unresolved()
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
