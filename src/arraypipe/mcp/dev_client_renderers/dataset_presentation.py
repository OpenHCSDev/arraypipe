from __future__ import annotations

from collections.abc import Sequence
from typing import ClassVar

from arraypipe.agent.dto.dataset_inspection import DatasetFileQueryRecordSummary
from arraypipe.agent.dto.dataset_inspection_summary import (
    DatasetInspectionImageRecordSummary,
    DatasetInspectionResultFilePreview,
    DatasetInspectionResultFileRecordSummary,
)
from arraypipe.mcp.dev_client_rendering import McpDevOutputRenderer
from python_introspect import JsonObject, JsonValue

FileRecord = (
    DatasetInspectionImageRecordSummary
    | DatasetInspectionResultFileRecordSummary
    | DatasetFileQueryRecordSummary
)


def json_member(bag: JsonObject, name: str) -> JsonValue:
    """Read one member of a dynamic JSON bag that no DTO class models.

    File stat metadata (``size``/``modified``), CSV preview rows, ROI examples
    and handler source diagnostics are open JSON objects on the wire; their
    members are conventions of the producing reader, not declared fields.
    """
    return bag[name] if name in bag else None


class DatasetFileRecordPresentation:
    """Shared presentation of inventory file records and their stat metadata."""

    MODIFIED: ClassVar[str] = "modified"
    SIZE: ClassVar[str] = "size"

    @classmethod
    def modified(cls, record: FileRecord) -> str | None:
        modified = json_member(record.metadata, cls.MODIFIED)
        return None if modified is None else McpDevOutputRenderer.text(modified)

    @classmethod
    def metadata_suffix(cls, record: FileRecord) -> str:
        parts = [
            f"{name}={McpDevOutputRenderer.text(value)}"
            for name in (cls.MODIFIED, cls.SIZE)
            if (value := json_member(record.metadata, name)) is not None
        ]
        return " " + " ".join(parts) if parts else ""

    @classmethod
    def modified_summary_line(
        cls, label: str, records: Sequence[FileRecord]
    ) -> str | None:
        modified_values = tuple(
            modified for record in records if (modified := cls.modified(record))
        )
        if not modified_values:
            return None
        distinct_values = tuple(sorted(set(modified_values)))
        latest, earliest = distinct_values[-1], distinct_values[0]
        if len(distinct_values) == 1:
            return f"{label}: {latest}"
        older_record_count = sum(1 for value in modified_values if value != latest)
        return (
            f"{label}: mixed latest={latest} earliest={earliest} "
            f"distinct={len(distinct_values)} older_records={older_record_count}"
        )

    @classmethod
    def query_record_lines(
        cls, records: Sequence[DatasetFileQueryRecordSummary]
    ) -> list[str]:
        lines: list[str] = []
        for record in records:
            lines.extend(
                record.render_query_lines(
                    suffix=cls.metadata_suffix(record),
                    format_text=McpDevOutputRenderer.text,
                    preview_lines=ResultPreviewPresentation.lines,
                )
            )
        return lines


class ResultPreviewPresentation:
    """Bounded text, CSV and ROI previews of one analysis artifact."""

    MAX_TEXT_PREVIEW_LINES: ClassVar[int] = 3
    MAX_CSV_PREVIEW_ROWS: ClassVar[int] = 3
    MAX_CSV_PREVIEW_COLUMNS: ClassVar[int] = 8
    MAX_TEXT_PREVIEW_CHARS: ClassVar[int] = 180
    MAX_CSV_CELL_CHARS: ClassVar[int] = 90
    MAX_CSV_COLUMN_CHARS: ClassVar[int] = 48
    MAX_CSV_ROW_CHARS: ClassVar[int] = 520

    @classmethod
    def lines(cls, preview: DatasetInspectionResultFilePreview | None) -> list[str]:
        return [] if preview is None else preview.render_preview_lines(cls)

    @classmethod
    def _roi_lines(cls, preview: DatasetInspectionResultFilePreview) -> list[str]:
        member_text = (
            preview.for_preview_roi_lines()
        )
        lines = [
            f"  roi preview: count={preview.roi_count} {member_text}"
            f"area={cls._roi_area_text(preview)}"
        ]
        for example in preview.roi_examples[:3]:
            lines.append(
                "  roi example: "
                f"label={McpDevOutputRenderer.text(json_member(example, 'label'))} "
                f"area={McpDevOutputRenderer.text(json_member(example, 'area'))} "
                f"bbox={McpDevOutputRenderer.json_text(json_member(example, 'bbox'))} "
                "centroid="
                f"{McpDevOutputRenderer.json_text(json_member(example, 'centroid'))}"
            )
        if preview.truncated:
            lines.append("  roi preview: ...")
        return lines

    @staticmethod
    def _roi_area_text(preview: DatasetInspectionResultFilePreview) -> str:
        return preview.roi_area_summary_text()

    @classmethod
    def _csv_lines(cls, preview: DatasetInspectionResultFilePreview) -> list[str]:
        columns, rows = preview.csv_columns, preview.csv_rows
        if not columns or not rows:
            return []
        if not all(columns) or len(set(columns)) != len(columns):
            return []
        lines = [f"  csv columns: {cls._csv_columns_text(columns)}"]
        visible_rows = rows[: cls.MAX_CSV_PREVIEW_ROWS]
        lines.extend(f"  csv row: {cls._csv_row_text(columns, row)}" for row in visible_rows)
        omitted_row_count = len(rows) - len(visible_rows)
        if omitted_row_count > 0:
            lines.append(
                "  csv preview: "
                f"showing {len(visible_rows)}/{len(rows)} rows; "
                f"{omitted_row_count} more in payload"
            )
        if preview.truncated:
            lines.append("  csv preview: ...")
        return lines

    @classmethod
    def _is_compact_cell(cls, value_text: str) -> bool:
        return (
            len(value_text) <= cls.MAX_CSV_CELL_CHARS
            and "\n" not in value_text
            and "\r" not in value_text
        )

    @classmethod
    def _csv_row_text(cls, columns: tuple[str, ...], row: JsonObject) -> str:
        compact_cells: list[str] = []
        wide_columns: list[str] = []
        for column in columns:
            value_text = McpDevOutputRenderer.text(json_member(row, column))
            column_text = cls.bounded(column, cls.MAX_CSV_COLUMN_CHARS)
            if cls._is_compact_cell(value_text):
                compact_cells.append(f"{column_text}={value_text}")
            else:
                wide_columns.append(column_text)
        row_text = ", ".join(compact_cells) if compact_cells else "<no compact cells>"
        if wide_columns:
            row_text = f"{row_text}; omitted wide cells: {', '.join(wide_columns)}"
        return cls.bounded(row_text, cls.MAX_CSV_ROW_CHARS)

    @classmethod
    def _csv_columns_text(cls, columns: tuple[str, ...]) -> str:
        visible_columns = columns[: cls.MAX_CSV_PREVIEW_COLUMNS]
        column_text = ", ".join(
            cls.bounded(column, cls.MAX_CSV_COLUMN_CHARS) for column in visible_columns
        )
        hidden_count = len(columns) - len(visible_columns)
        if hidden_count > 0:
            column_text = f"{column_text}; {hidden_count} more columns"
        return cls.bounded(column_text, cls.MAX_CSV_ROW_CHARS)

    @classmethod
    def bounded(cls, text: str, max_chars: int | None = None) -> str:
        limit = cls.MAX_TEXT_PREVIEW_CHARS if max_chars is None else max_chars
        return text if len(text) <= limit else f"{text[:limit]}..."
