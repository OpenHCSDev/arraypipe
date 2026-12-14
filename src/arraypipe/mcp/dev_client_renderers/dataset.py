"""Dataset inspection, query, sampling and streaming renderers for the MCP dev client."""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from math import prod
from pathlib import Path
from typing import ClassVar

from arraypipe.agent.dto.execution_connection import ExecutionConnectionSpec
from arraypipe.axes.axis_declarations import AxisFamily
from arraypipe.mcp.dev_client_render_options import McpDevOutputRenderOptions
from arraypipe.mcp.dev_client_renderers.dataset_presentation import (
    DatasetFileRecordPresentation,
    ResultPreviewPresentation,
    json_member,
)
from arraypipe.mcp.dev_client_rendering import McpDevOutputRenderer

from arraypipe.agent.dto.dataset_inspection_summary import (
    DatasetInspectionComponentSummary,
    DatasetInspectionComponentValue,
    DatasetInspectionHandlerCandidate,
    DatasetInspectionImageRecordSummary,
    DatasetInspectionIssueCode,
)
from arraypipe.agent.dto.dataset_inspection import (
    DatasetFileQueryRecordSummary,
    DatasetFileQueryResult,
    DatasetFileStreamResult,
    DatasetImageSampleResult,
    DatasetPathInspectionResult,
)
from arraypipe.dataset_sources.file_inventory import DatasetFileKind


def _dimensions_text(values: Sequence[object] | None) -> str:
    return "<none>" if values is None else "x".join(str(value) for value in values)


class DatasetImageSampleRenderer(McpDevOutputRenderer):
    """Compact renderer for sampled dataset image pixels and statistics."""

    output_contract = DatasetImageSampleResult
    unavailable_summary = "Sample failed: <unavailable>"

    @classmethod
    def render_payload(
        cls, sample: DatasetImageSampleResult, options: McpDevOutputRenderOptions
    ) -> str:
        if sample.errors:
            return "Sample failed:"
        sample_value_count = cls.json_value_count(sample.sample_values)
        lines = [
            f"Image: {cls.text(sample.virtual_path)}",
            f"Source: {cls.text(sample.source_path)}",
            (
                "Resolution: "
                f"selected={cls.text(sample.selected_resolution_index)} "
                f"count={cls.text(sample.resolution_count)} "
                f"source_shape={_dimensions_text(sample.shape)} "
                f"resolution_shape={_dimensions_text(sample.resolution_shape)} "
                f"downsample_yx={_dimensions_text(sample.downsample_yx)}"
            ),
            (
                "Statistics: "
                f"scope={cls.text(sample.statistics_scope)} "
                f"dtype={cls.text(sample.dtype)} "
                f"min={cls.text(sample.minimum)} "
                f"max={cls.text(sample.maximum)} "
                f"mean={sample.for_sample_render_payload()}"
            ),
            (
                "Sample: "
                f"origin_yx={_dimensions_text(sample.sample_origin_yx)} "
                f"shape={_dimensions_text(sample.sample_shape)} "
                f"included={sample.sample_included}"
            ),
        ]
        if sample.sample_included:
            if sample_value_count <= 64:
                lines.append("Sample values:")
                lines.append(json.dumps(sample.sample_values, indent=2))
            else:
                lines.append(
                    f"Sample values: {sample_value_count} elements; "
                    "pass --json to print them."
                )
        else:
            lines.append(cls._omitted_line(sample))
        return "\n".join(lines)

    @classmethod
    def _omitted_line(cls, sample: DatasetImageSampleResult) -> str:
        omitted_reason = cls.text(sample.sample_omitted_reason)
        line = f"Sample values omitted: {omitted_reason}"
        required_elements = prod(sample.sample_shape) if sample.sample_shape else None
        if "max_array_elements" in omitted_reason and required_elements is not None:
            line += (
                f"; rerun with --max-array-elements {required_elements} "
                "or smaller --width/--height"
            )
        elif omitted_reason == "array_values_not_requested":
            line += "; rerun with --include-array-values"
            if required_elements is not None:
                line += f" --max-array-elements {required_elements}"
        return line


class DatasetInspectionRenderer(McpDevOutputRenderer):
    """Compact renderer for dataset inspection results."""

    output_contract = DatasetPathInspectionResult
    unavailable_summary = "Dataset inspection: unavailable"
    SAMPLE_FLAGS: ClassVar[str] = "--height 8 --width 8 --no-array-values"

    @classmethod
    def render_payload(
        cls,
        payload: DatasetPathInspectionResult,
        options: McpDevOutputRenderOptions,
    ) -> str:
        return cls.inspection_text(
            payload,
            lambda image_path: f"sample-dataset-image {payload.dataset_path} {image_path}",
        )

    @classmethod
    def inspection_text(
        cls,
        payload: DatasetPathInspectionResult,
        sample_command: Callable[[str], str],
    ) -> str:
        """Render an inspection; ``sample_command`` names the next sampling call."""
        if payload.errors:
            return "Dataset inspection: failed"
        image_files = payload.image_files
        result_files = payload.result_files
        parse = payload.parse_summary
        sampled_records = image_files.sampled_records
        result_records = result_files.sampled_records
        lines = [
            f"Dataset: {payload.dataset_path}",
            (
                f"Status: {payload.status.value} "
                f"confidence={payload.confidence.value} "
                f"source_format={cls.text(payload.detected_source_format)}"
            ),
            (
                f"Handler: {cls.text(payload.handler_class)} "
                f"parser={cls.text(payload.parser_class)}"
            ),
            (
                f"Images: count={image_files.count} "
                f"sampled={len(sampled_records) or len(image_files.sampled_files)} "
                f"truncated={image_files.truncated_file_count}"
            ),
            (
                f"Results: count={result_files.count} "
                f"sampled={len(result_records) or len(result_files.sampled_files)} "
                f"scanned={result_files.scanned_file_count} "
                f"truncated={result_files.truncated_file_count}"
            ),
            (
                f"Parse: attempted={parse.attempted_file_count} "
                f"parsed={parse.parsed_file_count} "
                f"failed={parse.failed_file_count} "
                f"skipped={parse.skipped_file_count}"
            ),
            (
                f"Geometry: grid={_dimensions_text(payload.grid_dimensions)} "
                f"pixel_size={cls.text(payload.pixel_size)}"
            ),
        ]
        workspace = payload.workspace_preparation
        lines.append(
            f"Workspace: {workspace.operation.value} "
            f"read_only={workspace.read_only_inspection} "
            f"required_before_execution={workspace.required_before_execution}"
        )
        workflow = payload.workflow_advice
        lines.extend(
            (
                f"Routing: scope={workflow.workflow_scope.value} "
                f"ingestion={workflow.ingestion_route.value} "
                f"owner={cls.text(workflow.ingestion_owner)} "
                f"source_bindings={workflow.source_binding_role.value}",
                f"UI next: document={cls.text(workflow.ui_code_document_id)} "
                f"operation={cls.text(workflow.ui_operation)}",
                f"Advice: {workflow.message}",
                f"Knowledge query: {workflow.knowledge_query}",
            )
        )
        if payload.format_specific_handler_candidates:
            lines.append("Format-specific handler candidates:")
            lines.extend(
                cls._handler_candidate_line(candidate)
                for candidate in payload.format_specific_handler_candidates
            )
        if payload.components:
            lines.extend(_DatasetInspectionComponentsRenderer(payload.components).lines())
        if payload.source_diagnostics:
            lines.append(f"Source diagnostics: {len(payload.source_diagnostics)}")
            lines.extend(
                f"- {cls.text(json_member(diagnostic, 'diagnostic_type'))}: "
                f"{cls.text(json_member(diagnostic, 'message'))}"
                for diagnostic in payload.source_diagnostics
            )
        modified_line = DatasetFileRecordPresentation.modified_summary_line(
            "Sampled artifacts modified", (*sampled_records, *result_records)
        )
        if modified_line is not None:
            lines.append(modified_line)
        if sampled_records:
            lines.append("Sample records:")
            lines.extend(cls._image_record_lines(sampled_records))
            sample_path = cls._preferred_sample_record(sampled_records).virtual_path
            lines.append(f"Next: {sample_command(sample_path)} {cls.SAMPLE_FLAGS}")
        elif image_files.sampled_files:
            lines.append("Sample paths:")
            lines.extend(f"- {path}" for path in image_files.sampled_files)
            lines.append(
                f"Next: {sample_command(image_files.sampled_files[0])} "
                f"{cls.SAMPLE_FLAGS}"
            )
        if result_records:
            lines.append("Result records:")
            for record in result_records:
                lines.append(
                    f"- {record.relative_path} type={record.file_format}"
                    f"{DatasetFileRecordPresentation.metadata_suffix(record)}"
                )
                lines.extend(ResultPreviewPresentation.lines(record.preview))
        return "\n".join(lines)

    @classmethod
    def _handler_candidate_line(cls, candidate: DatasetInspectionHandlerCandidate) -> str:
        return (
            f"  - {candidate.source_format} "
            f"parser={candidate.parser_class} "
            f"recognized={candidate.recognized_file_count}/"
            f"{candidate.tested_file_count} "
            f"root={candidate.root_dir} "
            f"metadata_detected={candidate.metadata_detected} "
            f"diagnostic={cls.text(candidate.metadata_diagnostic)}"
        )

    @staticmethod
    def _image_record_lines(
        records: Sequence[DatasetInspectionImageRecordSummary],
    ) -> list[str]:
        return [
            f"- {record.virtual_path}"
            + (
                f" -> {record.source_path}"
                if record.source_path
                not in {record.virtual_path, record.full_virtual_path}
                else ""
            )
            + DatasetFileRecordPresentation.metadata_suffix(record)
            for record in records
        ]

    @staticmethod
    def _preferred_sample_record(
        records: Sequence[DatasetInspectionImageRecordSummary],
    ) -> DatasetInspectionImageRecordSummary:
        """The most recently modified record, the first one on ties."""
        modified_records = [
            (modified, -index, record)
            for index, record in enumerate(records)
            if (modified := DatasetFileRecordPresentation.modified(record)) is not None
        ]
        if not modified_records:
            return records[0]
        return max(modified_records, key=lambda item: item[:2])[2]

@dataclass(frozen=True, slots=True)
class _DatasetInspectionComponentsRenderer:
    """Compact component and axis-summary rendering bound to one component list."""

    components: Sequence[DatasetInspectionComponentSummary]

    @staticmethod
    def _component_value_text(value: DatasetInspectionComponentValue) -> str:
        return value.key if value.label is None else f"{value.key} ({value.label})"

    @staticmethod
    def _summary_axis_names() -> tuple[str, ...]:
        """Partition axis first, then the variable axes in declaration order."""
        family = AxisFamily.active()
        return (
            family.partition_axis().name,
            *(axis.name for axis in family.variable_axes()),
        )

    def component_lines(self) -> list[str]:
        return [
            f"- {component.component}: count={component.count} "
            f"source={component.source.value} "
            "values="
            f"{', '.join(self._component_value_text(value) for value in component.values) or '<none>'} "
            f"truncated={component.truncated_value_count}"
            for component in self.components
        ]

    def axis_summary_line(self) -> str:
        counts = {component.component: component.count for component in self.components}
        sizes = " ".join(
            f"{name}={counts[name] if name in counts else '<unknown>'}"
            for name in self._summary_axis_names()
        )
        profile = ",".join(
            (
                f"unknown-{axis.name}"
                if axis.name not in counts
                else f"multi-{axis.name}"
                if counts[axis.name] > 1
                else f"single-{axis.name}"
            )
            for axis in AxisFamily.active().variable_axes()
        )
        return f"Axis sizes: {sizes} profile={profile}"

    def metadata_sources_line(self) -> str:
        sources = {
            component.component: component.source.value for component in self.components
        }
        ordered_parts = [
            f"{name}={sources[name]}"
            for name in self._summary_axis_names()
            if name in sources
        ]
        return f"Metadata sources: {', '.join(ordered_parts) or '<none>'}"

    def lines(self) -> list[str]:
        return [
            self.axis_summary_line(),
            self.metadata_sources_line(),
            "Components:",
            *self.component_lines(),
        ]


class DatasetFileQueryRenderer(McpDevOutputRenderer):
    """Compact renderer for dataset file query results."""

    output_contract = DatasetFileQueryResult
    unavailable_summary = "Dataset file query: unavailable"

    @classmethod
    def render_payload(
        cls, payload: DatasetFileQueryResult, options: McpDevOutputRenderOptions
    ) -> str:
        if payload.errors:
            return "Dataset file query: failed"
        records = payload.records
        lines = [
            f"Dataset file query: {payload.dataset_path}",
            (
                f"Result: returned={payload.returned_count} "
                f"total={payload.total_count} "
                f"offset={payload.offset} "
                f"limit={payload.limit} "
                f"truncated={payload.truncated_count}"
            ),
            (
                f"Handler: {cls.text(payload.handler_class)} "
                f"parser={cls.text(payload.parser_class)}"
            ),
        ]
        for line in (
            DatasetFileRecordPresentation.modified_summary_line(
                "Returned records modified", records
            ),
            cls._stale_result_line(records),
            cls._record_root_line(payload.dataset_path, records),
        ):
            if line is not None:
                lines.append(line)
        if records:
            lines.append("Records:")
            lines.extend(DatasetFileRecordPresentation.query_record_lines(records))
        else:
            lines.append("Records: <none>")
        if payload.truncated_count > 0:
            lines.append(
                "Next page: rerun with "
                f"--offset {payload.offset + payload.returned_count} "
                f"--limit {payload.limit}"
            )
        result_query_line = cls._result_query_line(payload)
        if result_query_line is not None:
            lines.append(result_query_line)
        return "\n".join(lines)

    @staticmethod
    def _record_root_line(
        dataset_path: str, records: Sequence[DatasetFileQueryRecordSummary]
    ) -> str | None:
        if not dataset_path:
            return None
        query_root = Path(dataset_path)
        record_roots: list[str] = []
        for record in records:
            if not record.full_path or not record.relative_path:
                continue
            root = Path(record.full_path)
            for part in Path(record.relative_path).parts:
                if part not in ("", "."):
                    root = root.parent
            if root != query_root and str(root) not in record_roots:
                record_roots.append(str(root))
        if not record_roots:
            return None
        displayed_roots = ", ".join(record_roots[:3])
        if len(record_roots) > 3:
            displayed_roots = f"{displayed_roots}, ... (+{len(record_roots) - 3})"
        return (
            f"Record file roots: {displayed_roots} "
            "(differs from query root; inventory may expose materialized outputs)"
        )

    @staticmethod
    def _result_query_line(payload: DatasetFileQueryResult) -> str | None:
        warning_codes = {warning.code for warning in payload.warnings}
        if (
            DatasetInspectionIssueCode.RESULT_FILES_AVAILABLE.value not in warning_codes
            or not payload.dataset_path
        ):
            return None
        source_format_option = (
            f" --source-format {payload.detected_source_format}"
            if payload.detected_source_format
            else ""
        )
        return (
            f"Next: query-dataset-files {payload.dataset_path}{source_format_option} "
            "--kind result --include-previews"
        )

    @staticmethod
    def _stale_result_line(
        records: Sequence[DatasetFileQueryRecordSummary],
    ) -> str | None:
        def modified_values(kind: DatasetFileKind) -> tuple[str, ...]:
            return tuple(
                modified
                for record in records
                if record.kind is kind
                and (modified := DatasetFileRecordPresentation.modified(record))
                is not None
            )

        image_modified = modified_values(DatasetFileKind.IMAGE)
        result_modified = modified_values(DatasetFileKind.RESULT)
        if not image_modified or not result_modified:
            return None
        latest_image = max(image_modified)
        older_result_count = sum(
            1 for modified in result_modified if modified < latest_image
        )
        if older_result_count == 0:
            return None
        return (
            "Potential stale results: "
            f"{older_result_count} result artifact(s) are older than the latest "
            f"image record ({latest_image}); confirm they belong to the current "
            "pipeline/run before using them."
        )


class DatasetFileStreamRenderer(McpDevOutputRenderer):
    """Compact renderer for dataset file stream results."""

    output_contract = DatasetFileStreamResult
    unavailable_summary = "Dataset file stream: unavailable"

    MAX_PATH_LINES: ClassVar[int] = 8
    MAX_STATUS_LINES: ClassVar[int] = 5

    @classmethod
    def render_payload(
        cls, payload: DatasetFileStreamResult, options: McpDevOutputRenderOptions
    ) -> str:
        if payload.errors:
            return "Dataset file stream: failed"
        connection = payload.connection
        lines = [
            f"Dataset file stream: {payload.dataset_path}",
            (
                f"Viewer: {cls.text(payload.viewer_type)} "
                f"config={payload.viewer_config_key} "
                f"host={connection.host} "
                f"port={cls.text(connection.port)} "
                f"transport={cls.text(connection.transport_mode)} "
                f"persistent={connection.persistent}"
            ),
            (
                f"Files: requested={len(payload.requested_paths)} "
                f"resolved={len(payload.resolved_records)} "
                f"images={len(payload.streamed_image_paths)} "
                f"rois={len(payload.streamed_roi_paths)} "
                f"skipped={len(payload.skipped_records)}"
            ),
            (
                f"Handler: {cls.text(payload.handler_class)} "
                f"parser={cls.text(payload.parser_class)}"
            ),
        ]
        lines.extend(cls._bounded_lines("Images", payload.streamed_image_paths))
        lines.extend(cls._bounded_lines("ROIs", payload.streamed_roi_paths))
        if payload.skipped_records:
            lines.append("Skipped:")
            lines.extend(
                DatasetFileRecordPresentation.query_record_lines(
                    payload.skipped_records[: cls.MAX_PATH_LINES]
                )
            )
            if len(payload.skipped_records) > cls.MAX_PATH_LINES:
                lines.append(
                    f"- ... {len(payload.skipped_records) - cls.MAX_PATH_LINES} more"
                )
        lines.extend(
            cls._bounded_lines("Status", payload.status_messages, cls.MAX_STATUS_LINES)
        )
        connection.for_connection_render_payload(payload, cls, lines)
        return "\n".join(lines)

    @classmethod
    def _bounded_lines(
        cls,
        heading: str,
        values: Sequence[str],
        limit: int | None = None,
    ) -> list[str]:
        bound = cls.MAX_PATH_LINES if limit is None else limit
        if not values:
            return []
        lines = [f"{heading}:", *(f"- {value}" for value in values[:bound])]
        if len(values) > bound:
            lines.append(f"- ... {len(values) - bound} more")
        return lines

    @classmethod
    def _viewer_command_options(cls, connection: ExecutionConnectionSpec) -> str:
        parts = [f"--port {connection.port}"]
        if connection.host not in ("", "localhost"):
            parts.append(f"--host {connection.host}")
        connection.for_connection_viewer_command_options(parts, cls)
        return " ".join(parts)
