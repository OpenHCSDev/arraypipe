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
from arraypipe.agent.services.dataset_inspection_filename_parser import (
    parse_dataset_filenames,
    project_file_query_record,
    skipped_parsed_files,
)
from arraypipe.dataset_sources.file_inventory import ImageFileSelection
from polystore.base import ImageSamplingRequest
from arraypipe.agent.capability_transport import tool_name
from arraypipe.authoring.ui_identities import DatasetListCodeDocumentIdentity
from arraypipe.dataset_sources.source import (
    AutoDetectedSource,
    DatasetSource,
    DatasetSourceChoice,
    DeclaredFileSource,
)
from polystore.filemanager import FileManager
from arraypipe.agent.dto.dataset_inspection_summary import (
    DatasetInspectionHandlerCandidate,
    DatasetInspectionIngestionRoute,
    DatasetInspectionSourceBindingRole,
    DatasetInspectionWorkflowScope,
)
from arraypipe.agent.services.dataset_inspection_components import _DATASET_METADATA_ERRORS
from arraypipe.authoring.session.operations.datasets import InitializeDatasets
from typing import cast
from polystore.constants import Backend
from zmqruntime.startup import EndpointStartupPhase, EndpointStartupStatus
from arraypipe.agent.dto.dataset_inspection import (
    LocalDatasetTarget,
)
from arraypipe.agent.dto.dataset_inspection_summary import (
    DatasetInspectionDefaults,
    DatasetInspectionImageRecordSummary,
    DatasetInspectionResultFilePreview,
    DatasetInspectionResultFileRecordSummary,
    DatasetInspectionResultFileSummary,
)
from arraypipe.agent.path_policy import AgentPathPolicy
from arraypipe.agent.services.dataset_inspection_components import (
    DatasetInspectionComponentMetadataAccess,
)
from arraypipe.agent.services.dataset_inspection_policies import (
    DatasetInspectionContext,
    DatasetInspectionFileManagerFactory,
    DatasetInspectionPathPlanningConfigProvider,
)
from arraypipe.config.pipeline_config import PathPlanningConfig
from arraypipe.dataset_sources.file_inventory import DatasetFileSelection
from arraypipe.source.file_records import DatasetResultFileRecord
from arraypipe.dataset_sources.metadata_component_values import AnalysisResultDirectory
from arraypipe.source.result_preview import DatasetResultFilePreviewReader


_WORKFLOW_ADVICE_KNOWLEDGE_QUERY = "source model dataset source bindings"


def discover_handler_candidates(
    *,
    requested_source_format: str,
    selected_handler: DatasetSource,
    dataset_path: Path,
    filemanager: FileManager,
    max_files_to_parse: int,
) -> tuple[DatasetInspectionHandlerCandidate, ...]:
    """Recover format-specific candidates from registered parser/detector owners."""
    source_paths, handler_types = DatasetSourceChoice.named(
        requested_source_format
    ).format_specific_inspection_targets(
        selected_handler,
        dataset_path,
        max_files_to_parse=max_files_to_parse,
    )
    candidates = []
    for handler_type in handler_types:
        candidate = _inspect_handler_candidate(
            handler_type=handler_type,
            source_paths=source_paths,
            dataset_path=dataset_path,
            filemanager=filemanager,
        )
        if candidate is not None:
            candidates.append(candidate)
    return tuple(candidates)


def candidate_supports_explicit_incomplete_export(
    candidate: DatasetInspectionHandlerCandidate,
) -> bool:
    """Project the candidate handler's declaration-owned subset policy."""
    return DatasetSource.__registry__[
        candidate.source_format
    ].supports_explicit_incomplete_export()


def _inspect_handler_candidate(
    *,
    handler_type: type[DatasetSource],
    source_paths: tuple[str, ...],
    dataset_path: Path,
    filemanager: FileManager,
) -> DatasetInspectionHandlerCandidate | None:
    try:
        handler = handler_type.create(filemanager=filemanager)
        handler.dataset_root = dataset_path
        parser = handler.parser
        if parser is None:
            return None
        recognized_file_count = sum(
            bool(parser.can_parse(Path(source_path).name))
            for source_path in source_paths
        )
        root_dir = handler.root_dir
    except _DATASET_METADATA_ERRORS:
        return None

    tested_file_count = len(source_paths)
    recognizes_all = recognized_file_count == tested_file_count
    expected_root = (dataset_path / root_dir).resolve()
    files_under_expected_root = all(
        Path(source_path).resolve().is_relative_to(expected_root)
        for source_path in source_paths
    )
    if not recognizes_all or not files_under_expected_root:
        return None

    metadata_detected = False
    metadata_file_path: str | None = None
    metadata_diagnostic: str | None = None
    try:
        metadata_detected = bool(handler_type.detect(dataset_path, filemanager))
    except _DATASET_METADATA_ERRORS as exc:
        metadata_diagnostic = str(exc)
    try:
        metadata_file_path = str(
            handler.metadata_handler.at(dataset_path).find_metadata_file()
        )
    except _DATASET_METADATA_ERRORS as exc:
        if metadata_diagnostic is None:
            metadata_diagnostic = str(exc)

    return DatasetInspectionHandlerCandidate(
        source_format=handler.source_name,
        handler_class=type(handler).__name__,
        parser_class=type(parser).__name__,
        root_dir=root_dir,
        tested_file_count=tested_file_count,
        recognized_file_count=recognized_file_count,
        recognizes_all_tested_files=recognizes_all,
        files_under_expected_root=files_under_expected_root,
        metadata_detected=metadata_detected,
        metadata_file_path=metadata_file_path,
        metadata_diagnostic=metadata_diagnostic,
    )


def _candidate_evidence(candidate: DatasetInspectionHandlerCandidate) -> str:
    detection = (
        f"metadata detected at {candidate.metadata_file_path}"
        if candidate.metadata_detected
        else "metadata detection unsatisfied"
    )
    diagnostic = (
        f" ({candidate.metadata_diagnostic})" if candidate.metadata_diagnostic else ""
    )
    return (
        f"{candidate.source_format} parser {candidate.parser_class} recognized "
        f"{candidate.recognized_file_count}/{candidate.tested_file_count} source "
        f"filenames under root_dir={candidate.root_dir!r}; {detection}{diagnostic}"
    )


def _make_workflow_advice(
    *,
    ingestion_route: DatasetInspectionIngestionRoute,
    ingestion_owner: str | None,
    source_binding_role: DatasetInspectionSourceBindingRole,
    probable_native_ingestion_owners: tuple[str, ...] = (),
    message: str,
) -> DatasetInspectionWorkflowAdvice:
    return DatasetInspectionWorkflowAdvice(
        workflow_scope=DatasetInspectionWorkflowScope.DIAGNOSTIC,
        ingestion_route=ingestion_route,
        ingestion_owner=ingestion_owner,
        source_binding_role=source_binding_role,
        ui_code_document_id=DatasetListCodeDocumentIdentity.require_value(),
        ui_operation=InitializeDatasets.operation_id,
        knowledge_query=_WORKFLOW_ADVICE_KNOWLEDGE_QUERY,
        probable_native_ingestion_owners=probable_native_ingestion_owners,
        message=message,
    )


def workflow_advice_for_handler(
    handler: DatasetSource,
    *,
    format_specific_candidates: tuple[DatasetInspectionHandlerCandidate, ...] = (),
    requested_source_format: str = AutoDetectedSource.source_name,
) -> DatasetInspectionWorkflowAdvice:
    """Route inspection evidence without replacing the selected source owner."""
    ingestion_owner = handler.source_name
    projects_bindings = type(handler).projects_declared_source_bindings()
    selection_role = type(handler).source_selection_role()
    supported_partial_candidates = tuple(
        candidate
        for candidate in format_specific_candidates
        if candidate_supports_explicit_incomplete_export(candidate)
    )
    unsupported_partial_candidates = tuple(
        candidate
        for candidate in format_specific_candidates
        if candidate not in supported_partial_candidates
    )
    probable_native_owners = tuple(
        candidate.source_format for candidate in supported_partial_candidates
    )
    if unsupported_partial_candidates and not supported_partial_candidates:
        ingestion_route = DatasetInspectionIngestionRoute.SOURCE_BINDINGS_HANDLER
        ingestion_owner = DeclaredFileSource.require_registered_source().source_name
        source_binding_role = DatasetInspectionSourceBindingRole.INGESTION_OWNER
        evidence = "; ".join(
            _candidate_evidence(candidate)
            for candidate in unsupported_partial_candidates
        )
        message = (
            "A registered format-specific parser recognizes these filenames, "
            f"but its owner requires the complete native detection contract: {evidence}. "
            "Do not explicitly select that native source format while its "
            "required metadata is absent. Obtain the complete vendor export for "
            "native dataset semantics. If these are intentionally loose, ordinary "
            "image files, declare their file selection and axis "
            "identity in SourceBindingsConfig so SourceBindingsSource owns "
            "ingestion instead of accepting the broad decoder's inferred sample "
            "layout."
        )
    elif supported_partial_candidates:
        ingestion_route = DatasetInspectionIngestionRoute.DETECTED_HANDLER
        source_binding_role = (
            DatasetInspectionSourceBindingRole.SEMANTIC_SELECTION
            if projects_bindings
            else DatasetInspectionSourceBindingRole.NOT_PROJECTED_BY_HANDLER
        )
        evidence = "; ".join(
            _candidate_evidence(candidate)
            for candidate in supported_partial_candidates
        )
        unsupported_note = (
            " Other recognized filename candidates require their complete "
            "detection contract and are not eligible for explicit partial "
            "selection: "
            + "; ".join(
                _candidate_evidence(candidate)
                for candidate in unsupported_partial_candidates
            )
            + "."
            if unsupported_partial_candidates
            else ""
        )
        message = (
            f"Auto-detection selected the broad {ingestion_owner} handler, but "
            f"registered format-specific candidate evidence is stronger: {evidence}. "
            "This is a probable incomplete vendor export, not proof that the "
            "broad decoder is the better semantic owner. Prefer obtaining the "
            "complete vendor export so native auto-detection and full dataset "
            "metadata work. For a knowingly partial analysis, keep files under "
            "the candidate's declared root_dir and explicitly select that "
            "source_format; expect missing metadata-derived fields. Source "
            "bindings may name/select planes only when the selected handler "
            "projects them, and are not a replacement vendor decoder."
            f"{unsupported_note}"
        )
    elif selection_role.owns_declared_file_ingestion:
        ingestion_route = DatasetInspectionIngestionRoute.SOURCE_BINDINGS_HANDLER
        source_binding_role = DatasetInspectionSourceBindingRole.INGESTION_OWNER
        message = (
            "The SourceBindingsSource owns ingestion for this arbitrary image "
            "folder. Keep file selection, metadata extraction, and semantic "
            "aliases in SourceBindingsConfig."
        )
    else:
        ingestion_route = DatasetInspectionIngestionRoute.DETECTED_HANDLER
        source_binding_role = (
            DatasetInspectionSourceBindingRole.SEMANTIC_SELECTION
            if projects_bindings
            else DatasetInspectionSourceBindingRole.NOT_PROJECTED_BY_HANDLER
        )
        binding_message = (
            "SourceBindingsConfig may name or select the planes emitted by this "
            "handler; it does not open or replace the detected store."
            if projects_bindings
            else "This handler does not project declared source bindings."
        )
        selection_message = type(handler).source_selection_guidance()
        initialization_message = (
            DatasetSourceChoice.named(requested_source_format).initialization_description(ingestion_owner)
        )
        message = (
            f"Keep the detected {ingestion_owner} handler as the ingestion "
            "owner. For a visible workflow, add the dataset directory through "
            f"the dataset manager code document and {initialization_message}. "
            f"{selection_message} {binding_message}"
        )
    return _make_workflow_advice(
        ingestion_route=ingestion_route,
        ingestion_owner=ingestion_owner,
        source_binding_role=source_binding_role,
        probable_native_ingestion_owners=probable_native_owners,
        message=message,
    )


def unresolved_workflow_advice() -> DatasetInspectionWorkflowAdvice:
    return _make_workflow_advice(
        ingestion_route=DatasetInspectionIngestionRoute.UNRESOLVED,
        ingestion_owner=None,
        source_binding_role=DatasetInspectionSourceBindingRole.UNRESOLVED,
        message=(
            "No ingestion owner was selected. For an arbitrary TIFF, PNG, or "
            "similar folder, declare a non-empty SourceBindingsConfig so the "
            "SourceBindingsSource can own ingestion. For a structured container or "
            "native dataset store, repair or enable its decoder instead "
            "of routing it through the arbitrary-file fallback."
        ),
    )



class DatasetInspectionService:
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
