"""Bounded previews for dataset analysis result artifacts."""

from __future__ import annotations

import csv
import zipfile
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, is_dataclass
from pathlib import Path

from polystore.roi import ROI, ROIShape, load_rois_from_zip
from python_introspect import JsonValue, to_jsonable

from arraypipe.dataset_sources.file_records import DatasetResultFileRecord
from arraypipe.io.result_file_formats import RoiPreviewReader
from arraypipe.runtime.viewer.viewer_payload_summary import (
    hashable_json_value,
    semantic_roi_identity_from_metadata,
)


@dataclass(frozen=True)
class DatasetResultFilePreview:
    """Bounded preview for agent-facing result artifacts."""

    text_lines: tuple[str, ...] = ()
    csv_columns: tuple[str, ...] = ()
    csv_rows: tuple[Mapping[str, str], ...] = ()
    roi_count: int | None = None
    roi_member_count: int | None = None
    roi_duplicate_member_count: int | None = None
    roi_area_min: float | None = None
    roi_area_max: float | None = None
    roi_area_mean: float | None = None
    roi_examples: tuple[Mapping[str, JsonValue], ...] = ()
    truncated: bool = False
    omitted_reason: str | None = None

    def roi_area_summary_text(self) -> str:
        """Render the bounded ROI area summary, or ``<none>`` when absent."""
        bounds = (self.roi_area_min, self.roi_area_mean, self.roi_area_max)
        if all(value is None for value in bounds):
            return "<none>"
        min_text = "<none>" if self.roi_area_min is None else str(self.roi_area_min)
        mean_text = (
            "<none>" if self.roi_area_mean is None else f"{self.roi_area_mean:.3f}"
        )
        max_text = "<none>" if self.roi_area_max is None else str(self.roi_area_max)
        return f"min={min_text},mean={mean_text},max={max_text}"


class DatasetResultFilePreviewReader(RoiPreviewReader):
    """Read bounded previews for analysis result files."""

    DEFAULT_MAX_LINES = 8
    DEFAULT_MAX_BYTES = 64 * 1024

    @classmethod
    def preview(
        cls,
        record: DatasetResultFileRecord,
        *,
        max_lines: int = DEFAULT_MAX_LINES,
        max_bytes: int = DEFAULT_MAX_BYTES,
    ) -> DatasetResultFilePreview | None:
        return record.file_format.preview(
            cls, record, max_lines=max_lines, max_bytes=max_bytes
        )

    @staticmethod
    def _unreadable_preview(
        path: Path, max_bytes: int
    ) -> DatasetResultFilePreview | None:
        """Return the preview that says why the file is not read, if it is not."""
        if not path.exists():
            return DatasetResultFilePreview(omitted_reason="file does not exist")
        if path.stat().st_size > max_bytes:
            return DatasetResultFilePreview(
                omitted_reason=f"file exceeds max preview bytes ({max_bytes})"
            )
        return None

    @classmethod
    def text_preview(
        cls,
        record: DatasetResultFileRecord,
        *,
        max_lines: int,
        max_bytes: int,
    ) -> DatasetResultFilePreview:
        path = record.full_path_obj
        unreadable = cls._unreadable_preview(path, max_bytes)
        if unreadable is not None:
            return unreadable
        lines, truncated = cls._text_lines(path, max_lines=max_lines)
        return DatasetResultFilePreview(text_lines=lines, truncated=truncated)

    @classmethod
    def csv_preview(
        cls,
        record: DatasetResultFileRecord,
        *,
        max_lines: int,
        max_bytes: int,
    ) -> DatasetResultFilePreview:
        path = record.full_path_obj
        unreadable = cls._unreadable_preview(path, max_bytes)
        if unreadable is not None:
            return unreadable
        lines, truncated = cls._text_lines(path, max_lines=max_lines)
        columns, rows = cls._csv_table_from_path(path, max_rows=max_lines)
        return DatasetResultFilePreview(
            text_lines=lines,
            csv_columns=columns,
            csv_rows=rows,
            truncated=truncated,
        )

    @classmethod
    def roi_preview(
        cls,
        record: DatasetResultFileRecord,
        *,
        max_examples: int,
        max_bytes: int,
    ) -> DatasetResultFilePreview:
        path = record.full_path_obj
        if not path.exists():
            return DatasetResultFilePreview(omitted_reason="file does not exist")
        if path.stat().st_size > max_bytes:
            return DatasetResultFilePreview(
                omitted_reason=f"file exceeds max preview bytes ({max_bytes})"
            )
        try:
            rois = load_rois_from_zip(path)
        except (
            OSError,
            ValueError,
            TypeError,
            KeyError,
            RuntimeError,
            zipfile.BadZipFile,
        ) as exc:
            return DatasetResultFilePreview(
                omitted_reason=f"ROI preview failed: {type(exc).__name__}: {exc}"
            )

        bounded_examples = max(0, max_examples)
        semantic_rois = cls._semantic_rois(rois)
        areas = tuple(
            float(area)
            for roi in semantic_rois
            if isinstance((area := roi.metadata.get("area")), int | float)
        )
        return DatasetResultFilePreview(
            roi_count=len(semantic_rois),
            roi_member_count=len(rois),
            roi_duplicate_member_count=max(0, len(rois) - len(semantic_rois)),
            roi_area_min=min(areas) if areas else None,
            roi_area_max=max(areas) if areas else None,
            roi_area_mean=(sum(areas) / len(areas)) if areas else None,
            roi_examples=tuple(
                cls._roi_example(roi) for roi in semantic_rois[:bounded_examples]
            ),
            truncated=len(semantic_rois) > bounded_examples,
        )

    @classmethod
    def _semantic_rois(cls, rois: Sequence[ROI]) -> tuple[ROI, ...]:
        """Collapse archive members that represent one semantic ROI."""
        unique = {}
        for roi in rois:
            unique.setdefault(cls._semantic_roi_identity(roi), roi)
        return tuple(unique.values())

    @staticmethod
    def _semantic_roi_identity(roi: ROI):
        metadata = roi.metadata
        if metadata:
            return semantic_roi_identity_from_metadata(metadata)
        return tuple(
            DatasetResultFilePreviewReader._roi_shape_identity(shape)
            for shape in roi.shapes
        )

    @staticmethod
    def _roi_shape_identity(shape: ROIShape):
        if not is_dataclass(shape):
            return hashable_json_value(to_jsonable(shape.shape_type.value))
        return hashable_json_value(
            to_jsonable(
                {
                    "shape_type": shape.shape_type.value,
                    "fields": asdict(shape),
                }
            )
        )

    @staticmethod
    def _roi_example(roi: ROI) -> Mapping[str, JsonValue]:
        metadata = roi.metadata
        example: dict[str, JsonValue] = {
            "shape_count": len(roi.shapes),
        }
        for key in ("label", "area", "bbox", "centroid", "plane_indices"):
            if key in metadata:
                example[key] = to_jsonable(metadata[key])
        return example

    @staticmethod
    def _text_lines(path: Path, *, max_lines: int) -> tuple[tuple[str, ...], bool]:
        bounded_max_lines = max(0, max_lines)
        lines: list[str] = []
        with path.open("r", encoding="utf-8", errors="replace", newline="") as handle:
            for index, line in enumerate(handle):
                if index >= bounded_max_lines:
                    return tuple(lines), True
                lines.append(line.rstrip("\r\n"))
        return tuple(lines), False

    @staticmethod
    def _csv_table(
        lines: tuple[str, ...],
    ) -> tuple[tuple[str, ...], tuple[Mapping[str, str], ...]]:
        records = tuple(
            DatasetResultFilePreviewReader._csv_line_fields(line) for line in lines
        )
        return DatasetResultFilePreviewReader._csv_table_from_records(
            records,
            max_rows=len(lines),
        )

    @staticmethod
    def _csv_table_from_path(
        path: Path,
        *,
        max_rows: int,
    ) -> tuple[tuple[str, ...], tuple[Mapping[str, str], ...]]:
        try:
            with path.open(
                "r", encoding="utf-8", errors="replace", newline=""
            ) as handle:
                records = tuple(
                    tuple(field.strip() for field in row) for row in csv.reader(handle)
                )
        except csv.Error:
            return (), ()
        return DatasetResultFilePreviewReader._csv_table_from_records(
            records,
            max_rows=max_rows,
        )

    @staticmethod
    def _csv_table_from_records(
        records: tuple[tuple[str, ...], ...],
        *,
        max_rows: int,
    ) -> tuple[tuple[str, ...], tuple[Mapping[str, str], ...]]:
        if not records:
            return (), ()
        fallback_columns = records[0]
        fallback_columns = (
            fallback_columns
            if DatasetResultFilePreviewReader._valid_csv_header(fallback_columns)
            else ()
        )
        bounded_max_rows = max(0, max_rows)
        for index, columns in enumerate(records[:-1]):
            if not DatasetResultFilePreviewReader._valid_csv_header(columns):
                continue

            rows: list[Mapping[str, str]] = []
            for fields in records[index + 1 :]:
                if len(fields) != len(columns) or not any(fields):
                    break
                rows.append(dict(zip(columns, fields, strict=True)))
                if len(rows) >= bounded_max_rows:
                    break
            if rows:
                return columns, tuple(rows)
        return fallback_columns, ()

    @staticmethod
    def _csv_line_fields(line: str) -> tuple[str, ...]:
        try:
            parsed = next(csv.reader((line,)))
        except csv.Error:
            return ()
        return tuple(field.strip() for field in parsed)

    @staticmethod
    def _valid_csv_header(columns: tuple[str, ...]) -> bool:
        return bool(columns) and all(columns) and len(set(columns)) == len(columns)
