from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from enum import Enum

from python_introspect import JsonObject, JsonValue

from arraypipe.source.file_records import (
    DatasetVirtualPathFieldsMixin,
    RelativeFullPathFields,
)
from arraypipe.source.result_preview import DatasetResultFilePreview


class DatasetInspectionStatus(str, Enum):
    """Machine-readable dataset inspection outcome."""

    OK = "ok"
    PARTIAL = "partial"
    ERROR = "error"


class DatasetInspectionConfidence(str, Enum):
    """Confidence that the detected handler describes the supplied dataset."""

    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"
    NONE = "none"


class DatasetInspectionValueSource(str, Enum):
    """Source of one component value summary."""

    METADATA = "metadata"
    PARSED_FILENAMES = "parsed_filenames"
    METADATA_AND_PARSED_FILENAMES = "metadata_and_parsed_filenames"
    UNAVAILABLE = "unavailable"


class DatasetInspectionIssueCode(str, Enum):
    """Structured issue codes returned by dataset inspection."""

    PATH_POLICY_REJECTED = "dataset_path_policy_rejected"
    PATH_NOT_DIRECTORY = "dataset_path_not_directory"
    HANDLER_DETECTION_FAILED = "dataset_handler_detection_failed"
    METADATA_FILE_UNAVAILABLE = "dataset_metadata_file_unavailable"
    GRID_DIMENSIONS_UNAVAILABLE = "dataset_grid_dimensions_unavailable"
    PIXEL_SIZE_UNAVAILABLE = "dataset_pixel_size_unavailable"
    AVAILABLE_BACKENDS_UNAVAILABLE = "dataset_available_backends_unavailable"
    IMAGE_FILE_LISTING_FAILED = "dataset_image_file_listing_failed"
    RESULT_FILE_LISTING_FAILED = "dataset_result_file_listing_failed"
    RESULT_FILES_AVAILABLE = "dataset_result_files_available"
    NO_IMAGE_FILES = "dataset_no_image_files"
    PARSER_UNAVAILABLE = "dataset_parser_unavailable"
    PARSE_LIMIT_REACHED = "dataset_parse_limit_reached"
    PARSE_FAILURES = "dataset_parse_failures"
    LOW_PARSE_COVERAGE = "dataset_low_parse_coverage"
    SOURCE_DIAGNOSTICS_UNAVAILABLE = "dataset_source_diagnostics_unavailable"
    PROBABLE_NATIVE_HANDLER = "dataset_probable_native_handler"


class DatasetWorkspacePreparationOperation(str, Enum):
    """Workspace operation names surfaced by read-only inspection."""

    NONE = "none"
    INITIALIZE_WORKSPACE = "initialize_workspace"


class DatasetInspectionWorkflowScope(str, Enum):
    """Operational scope of a dataset-inspection response."""

    DIAGNOSTIC = "diagnostic"


class DatasetInspectionIngestionRoute(str, Enum):
    """Owner selected, or still needed, for source ingestion."""

    DETECTED_HANDLER = "detected_handler"
    SOURCE_BINDINGS_HANDLER = "source_bindings_handler"
    UNRESOLVED = "unresolved"


class DatasetInspectionSourceBindingRole(str, Enum):
    """Role source bindings play relative to the ingestion owner."""

    SEMANTIC_SELECTION = "semantic_selection"
    INGESTION_OWNER = "ingestion_owner"
    NOT_PROJECTED_BY_HANDLER = "not_projected_by_handler"
    UNRESOLVED = "unresolved"


class DatasetInspectionDefaults:
    """Default and bounded dataset-inspection limits."""

    DEFAULT_MAX_SAMPLE_FILES = 20
    DEFAULT_MAX_COMPONENT_VALUES = 25
    DEFAULT_MAX_PARSE_FAILURE_SAMPLES = 10
    DEFAULT_MAX_FILES_TO_PARSE = 50_000
    DEFAULT_MAX_AUTO_RESOLUTION_SIZE = 1024
    MIN_BOUND = 0
    MAX_SAMPLE_FILES = 200
    MAX_COMPONENT_VALUES = 500
    MAX_PARSE_FAILURE_SAMPLES = 200
    MAX_FILES_TO_PARSE = 250_000


@dataclass(frozen=True)
class MaxSampleFilesMaxComponentValuesMixin:
    """Shared max_sample_files, max_component_values, max_parse_failure_samples declarations."""

    max_sample_files: int = DatasetInspectionDefaults.DEFAULT_MAX_SAMPLE_FILES
    max_component_values: int = DatasetInspectionDefaults.DEFAULT_MAX_COMPONENT_VALUES
    max_parse_failure_samples: int = (
        DatasetInspectionDefaults.DEFAULT_MAX_PARSE_FAILURE_SAMPLES
    )
    max_files_to_parse: int = DatasetInspectionDefaults.DEFAULT_MAX_FILES_TO_PARSE


@dataclass(frozen=True)
class DatasetInspectionBounds(MaxSampleFilesMaxComponentValuesMixin):
    """Payload bounds for potentially large dataset folder inspections."""

    def tool_arguments(self) -> dict[str, JsonValue]:
        return {f.name: getattr(self, f.name) for f in dataclasses.fields(self)}

    def normalized(self) -> DatasetInspectionBounds:
        return DatasetInspectionBounds(
            max_sample_files=self._bounded(
                self.max_sample_files,
                DatasetInspectionDefaults.MAX_SAMPLE_FILES,
            ),
            max_component_values=self._bounded(
                self.max_component_values,
                DatasetInspectionDefaults.MAX_COMPONENT_VALUES,
            ),
            max_parse_failure_samples=self._bounded(
                self.max_parse_failure_samples,
                DatasetInspectionDefaults.MAX_PARSE_FAILURE_SAMPLES,
            ),
            max_files_to_parse=self._bounded(
                self.max_files_to_parse,
                DatasetInspectionDefaults.MAX_FILES_TO_PARSE,
            ),
        )

    def sample_strings(self, values: tuple[str, ...], limit: int) -> tuple[str, ...]:
        bounded_limit = max(int(limit), DatasetInspectionDefaults.MIN_BOUND)
        return tuple(values[:bounded_limit])

    @staticmethod
    def _bounded(value: int, maximum: int) -> int:
        return min(max(int(value), DatasetInspectionDefaults.MIN_BOUND), maximum)


@dataclass(frozen=True)
class DatasetInspectionComponentValue:
    """One component value observed in metadata, filenames, or both."""

    key: str
    label: str | None = None
    declared_in_metadata: bool = False
    observed_in_filenames: bool = False

    @property
    def display_text(self) -> str:
        return self.key if self.label is None else f"{self.key} ({self.label})"


@dataclass(frozen=True)
class DatasetInspectionComponentSummary:
    """Bounded values for one declared axis, named by its boundary name."""

    component: str
    source: DatasetInspectionValueSource
    count: int
    values: tuple[DatasetInspectionComponentValue, ...] = ()
    truncated_value_count: int = 0


@dataclass(frozen=True)
class DatasetInspectionImageRecordSummary(DatasetVirtualPathFieldsMixin):
    """One bounded image record exposed by dataset inventory inspection."""

    metadata: JsonObject = field(default_factory=dict)


@dataclass(frozen=True, kw_only=True)
class CountSampledFilesMixin:
    """Shared count, sampled_files, truncated_file_count declarations."""

    count: int = 0
    sampled_files: tuple[str, ...] = ()
    truncated_file_count: int = 0


@dataclass(frozen=True, kw_only=True)
class DatasetInspectionImageFileSummary(CountSampledFilesMixin):
    """Bounded image-file listing summary."""

    sampled_records: tuple[DatasetInspectionImageRecordSummary, ...] = ()


@dataclass(frozen=True, kw_only=True)
class DatasetResultFilePreviewFields:
    """Shared metadata and optional preview fields for dataset result file summaries."""

    metadata: JsonObject = field(default_factory=dict)
    preview: DatasetInspectionResultFilePreview | None = None


@dataclass(frozen=True)
class DatasetInspectionResultFileRecordSummary(
    RelativeFullPathFields,
    DatasetResultFilePreviewFields,
):
    """One bounded analysis artifact record exposed by dataset inspection."""

    file_format: str


@dataclass(frozen=True)
class DatasetInspectionResultFilePreview(DatasetResultFilePreview):
    """Bounded preview for one analysis artifact."""

    @classmethod
    def from_preview(
        cls,
        preview: DatasetResultFilePreview,
    ) -> DatasetInspectionResultFilePreview:
        return cls(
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

    def render_preview_lines(self, owner) -> list[str]:
        """Handle preview presence for ResultPreviewPresentation.lines."""
        if self.omitted_reason is not None:
            return [f'  preview omitted: {self.omitted_reason}']
        if self.roi_count is not None:
            return owner.roi_lines()
        csv_lines = owner.csv_lines()
        if csv_lines:
            return csv_lines
        if not self.text_lines:
            return []
        visible_lines = self.text_lines[:owner.MAX_TEXT_PREVIEW_LINES]
        lines = [f'  preview: {owner.bounded(line)}' for line in visible_lines]
        if self.truncated or len(self.text_lines) > len(visible_lines):
            lines.append('  preview: ...')
        return lines

    def for_preview_roi_lines(self):
        """Handle preview presence for ResultPreviewPresentation._roi_lines."""
        return f'members={self.roi_member_count} duplicate_members={self.roi_duplicate_member_count} ' if self.roi_member_count is not None and self.roi_duplicate_member_count is not None and (self.roi_duplicate_member_count > 0) else ''


@dataclass(frozen=True, kw_only=True)
class DatasetInspectionResultFileSummary(CountSampledFilesMixin):
    """Bounded result-artifact listing summary."""

    scanned_file_count: int = 0
    sampled_records: tuple[DatasetInspectionResultFileRecordSummary, ...] = ()


@dataclass(frozen=True)
class DatasetInspectionParseFailure:
    """One filename that could not be parsed by the selected handler parser."""

    filename: str
    reason: str


@dataclass(frozen=True)
class DatasetInspectionParseSummary:
    """Filename parse coverage for the inspected image files."""

    attempted_file_count: int = 0
    skipped_file_count: int = 0
    parsed_file_count: int = 0
    failed_file_count: int = 0
    failure_samples: tuple[DatasetInspectionParseFailure, ...] = ()
    truncated_failure_count: int = 0


@dataclass(frozen=True)
class DatasetInspectionWorkspacePreparation:
    """Whether execution still needs a mutating workspace-preparation step."""

    read_only_inspection: bool = True
    required_before_execution: bool = False
    operation: DatasetWorkspacePreparationOperation = (
        DatasetWorkspacePreparationOperation.NONE
    )
    reason: str | None = None


@dataclass(frozen=True)
class DatasetInspectionHandlerCandidate:
    """Format-specific handler evidence recovered from authoritative parsers."""

    source_format: str
    handler_class: str
    parser_class: str
    root_dir: str
    tested_file_count: int
    recognized_file_count: int
    recognizes_all_tested_files: bool
    files_under_expected_root: bool
    metadata_detected: bool
    metadata_file_path: str | None = None
    metadata_diagnostic: str | None = None


@dataclass(frozen=True)
class DatasetInspectionWorkflowAdvice:
    """Structured routing advice kept separate from decoder evidence."""

    workflow_scope: DatasetInspectionWorkflowScope = (
        DatasetInspectionWorkflowScope.DIAGNOSTIC
    )
    ingestion_route: DatasetInspectionIngestionRoute = (
        DatasetInspectionIngestionRoute.UNRESOLVED
    )
    ingestion_owner: str | None = None
    source_binding_role: DatasetInspectionSourceBindingRole = (
        DatasetInspectionSourceBindingRole.UNRESOLVED
    )
    ui_code_document_id: str | None = None
    ui_operation: str | None = None
    knowledge_query: str = "source model image sources"
    probable_native_ingestion_owners: tuple[str, ...] = ()
    message: str = ""
