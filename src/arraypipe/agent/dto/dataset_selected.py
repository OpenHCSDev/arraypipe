from __future__ import annotations

from dataclasses import dataclass, field

from typing import Annotated

from python_introspect import JsonObject, RegisteredClassChoices

from formbridge.contracts import AgentDataclassCliRequest, AgentResultEnvelope
from arraypipe.agent.dto.dataset_inspection import (
    DatasetTarget,
    DatasetFileFilterOptionsMixin,
    DatasetFileQueryOptionsMixin,
    DatasetFileQueryRequest,
    DatasetFileQueryResult,
    DatasetFileStreamOptionsMixin,
    DatasetFileStreamRequest,
    DatasetFileStreamResult,
    DatasetImageSampleOptionsMixin,
    DatasetImageSampleRequest,
    DatasetImageSampleResult,
    DatasetPathInspectionRequest,
    DatasetPathInspectionResult,
    SelectedDatasetFileQueryTarget,
    SelectedRowRoot,
)
from arraypipe.agent.dto.dataset_inspection_summary import (
    MaxSampleFilesMaxComponentValuesMixin,
)


@dataclass(frozen=True)
class SelectedDatasetTargetOptions(DatasetTarget):
    """Shared target controls for dataset manager-selected dataset operations."""

    pattern_format: str | None = None
    target: Annotated[
        type[SelectedDatasetFileQueryTarget],
        RegisteredClassChoices(SelectedDatasetFileQueryTarget),
    ] = SelectedRowRoot


@dataclass(frozen=True)
class SelectedDatasetFileFilterOptions(
    DatasetFileFilterOptionsMixin,
    SelectedDatasetTargetOptions,
):
    """Shared file filtering controls for selected-dataset operations."""

    limit: int = 1


@dataclass(frozen=True)
class SelectedDatasetImageInspectionRequest(
    MaxSampleFilesMaxComponentValuesMixin,
    SelectedDatasetTargetOptions,
    AgentDataclassCliRequest,
):
    """Inspect images for the dataset currently selected in the UI."""

    def to_dataset_path_inspection_request(
        self,
        *,
        dataset_path: str,
        source_format: str,
    ) -> DatasetPathInspectionRequest:
        return DatasetPathInspectionRequest.from_fields(
            dataset_path=dataset_path,
            source_format=source_format,
            pattern_format=self.pattern_format,
            max_sample_files=self.max_sample_files,
            max_component_values=self.max_component_values,
            max_parse_failure_samples=self.max_parse_failure_samples,
            max_files_to_parse=self.max_files_to_parse,
        )


@dataclass(frozen=True)
class SelectedDatasetFileQueryRequest(
    DatasetFileQueryOptionsMixin,
    SelectedDatasetFileFilterOptions,
    AgentDataclassCliRequest,
):
    """Query files for the dataset currently selected in the UI."""

    def to_dataset_file_query_request(
        self,
        *,
        dataset_path: str,
        source_format: str,
    ) -> DatasetFileQueryRequest:
        return DatasetFileQueryRequest(
            dataset_path=dataset_path,
            source_format=source_format,
            pattern_format=self.pattern_format,
            kind=self.kind,
            path_contains=self.path_contains,
            component_filters=self.component_filters,
            offset=self.offset,
            limit=self.limit,
            include_previews=self.include_previews,
            max_preview_lines=self.max_preview_lines,
            max_preview_bytes=self.max_preview_bytes,
        )


@dataclass(frozen=True)
class SelectedDatasetImageSampleRequest(
    DatasetImageSampleOptionsMixin,
    SelectedDatasetTargetOptions,
    AgentDataclassCliRequest,
):
    """Sample one image from the dataset currently selected in the UI."""

    image_path: str | None = None

    def to_dataset_image_sample_request(
        self,
        *,
        dataset_path: str,
        image_path: str,
        source_format: str,
    ) -> DatasetImageSampleRequest:
        return DatasetImageSampleRequest(
            dataset_path=dataset_path,
            image_path=image_path,
            source_format=source_format,
            pattern_format=self.pattern_format,
            y=self.y,
            x=self.x,
            height=self.height,
            width=self.width,
            resolution_index=self.resolution_index,
            max_auto_resolution_size=self.max_auto_resolution_size,
            include_array_values=self.include_array_values,
            max_array_elements=self.max_array_elements,
        )


@dataclass(frozen=True)
class SelectedDatasetFileStreamRequest(
    DatasetFileStreamOptionsMixin,
    SelectedDatasetFileFilterOptions,
    AgentDataclassCliRequest,
):
    """Stream files from the dataset currently selected in the UI."""

    def to_dataset_file_stream_request(
        self,
        *,
        dataset_path: str,
        context_dataset_path: str | None,
        source_format: str,
    ) -> DatasetFileStreamRequest:
        return DatasetFileStreamRequest(
            dataset_path=dataset_path,
            context_dataset_path=context_dataset_path,
            file_paths=self.file_paths,
            source_format=source_format,
            pattern_format=self.pattern_format,
            kind=self.kind,
            path_contains=self.path_contains,
            component_filters=self.component_filters,
            limit=self.limit,
            viewer_config_key=self.viewer_config_key,
            connection=self.connection,
            fresh_viewer=self.fresh_viewer,
        )


@dataclass(frozen=True, kw_only=True)
class SelectedDatasetResultEnvelope(AgentResultEnvelope):
    """Shared selected-dataset target context for UI selected-dataset results."""

    selected_dataset: JsonObject = field(default_factory=dict)
    target: type[SelectedDatasetFileQueryTarget] = SelectedRowRoot


@dataclass(frozen=True, kw_only=True)
class SelectedDatasetImageInspectionResult(SelectedDatasetResultEnvelope):
    """Image inspection for the single dataset currently selected in the UI."""

    inspection: DatasetPathInspectionResult | None = None

    def render_inspection_line(
        self,
        renderer: object,
        *,
        target_prefix: str,
    ) -> str:
        """Render the owned inspection payload or explicit empty placeholder."""
        return (
            "Inspection: <none>"
            if self.inspection is None
            else renderer.inspection_text(
                self.inspection,
                lambda image_path: f"selected-dataset-sample {target_prefix}{image_path}",
            )
        )


@dataclass(frozen=True, kw_only=True)
class SelectedDatasetFileQueryResult(SelectedDatasetResultEnvelope):
    """File query for the single dataset currently selected in the UI."""

    query: DatasetFileQueryResult | None = None


@dataclass(frozen=True, kw_only=True)
class SelectedDatasetImageSampleResult(SelectedDatasetResultEnvelope):
    """Bounded image sample for the single dataset currently selected in the UI."""

    image_path: str | None = None
    auto_selected_image_path: bool = False
    sample: DatasetImageSampleResult | None = None

    def render_sample_line(
        self,
        renderer: object,
        options: object,
    ) -> str:
        """Render the owned image sample payload or explicit empty placeholder."""
        return (
            "Sample: <none>"
            if self.sample is None
            else renderer.render_payload(self.sample, options)
        )


@dataclass(frozen=True, kw_only=True)
class SelectedDatasetFileStreamResult(SelectedDatasetResultEnvelope):
    """Streaming result for the single dataset currently selected in the UI."""

    stream: DatasetFileStreamResult | None = None

    def render_stream_line(
        self,
        renderer: object,
        options: object,
    ) -> str:
        """Render the owned file stream payload or explicit empty placeholder."""
        return (
            "Stream: <none>"
            if self.stream is None
            else renderer.render_payload(self.stream, options)
        )
