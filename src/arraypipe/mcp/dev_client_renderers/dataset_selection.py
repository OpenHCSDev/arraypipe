from __future__ import annotations

from arraypipe.mcp.dev_client_render_options import McpDevOutputRenderOptions
from arraypipe.mcp.dev_client_rendering import McpDevOutputRenderer
from python_introspect import dataclass_from_mapping

from arraypipe.agent.dto.dataset_selected import (
    SelectedDatasetFileQueryResult,
    SelectedDatasetFileStreamResult,
    SelectedDatasetImageInspectionResult,
    SelectedDatasetImageSampleResult,
)
from arraypipe.agent.dto.session import DatasetRowState
from arraypipe.mcp.dev_client_renderers.dataset import (
    DatasetFileQueryRenderer,
    DatasetFileStreamRenderer,
    DatasetImageSampleRenderer,
    DatasetInspectionRenderer,
)


class SelectedDatasetRenderer(McpDevOutputRenderer):
    """Shared header of results scoped to the dataset selected in the UI.

    Declares no output contract; each selected-dataset result renders its nested
    dataset result through that result's own renderer.
    """

    @classmethod
    def selected_dataset_line(cls, payload) -> str:
        row = cls.selected_row(payload)
        return (
            "Selected dataset: "
            f"{cls.text(None if row is None else row.name)} "
            f"root={cls.text(None if row is None else row.root)} "
            f"target={payload.target.name}"
        )

    @classmethod
    def selected_row(cls, payload) -> DatasetRowState | None:
        """The selected dataset manager row, declared by its state DTO."""
        return (
            dataclass_from_mapping(DatasetRowState, payload.selected_dataset)
            if payload.selected_dataset
            else None
        )


class SelectedDatasetImagesRenderer(SelectedDatasetRenderer):
    """Compact renderer for selected-dataset image inspection."""

    output_contract = SelectedDatasetImageInspectionResult
    unavailable_summary = "Selected dataset images: unavailable"

    @classmethod
    def render_payload(
        cls,
        payload: SelectedDatasetImageInspectionResult,
        options: McpDevOutputRenderOptions,
    ) -> str:
        lines = [cls.selected_dataset_line(payload)]
        if payload.errors:
            return "\n".join(("Selected dataset images: failed", *lines))
        target_prefix = (
            payload.target.cli_target_flag_prefix()
        )
        lines.append(
            payload.render_inspection_line(
                DatasetInspectionRenderer,
                target_prefix=target_prefix,
            )
        )
        return "\n".join(lines)


class SelectedDatasetFilesRenderer(SelectedDatasetRenderer):
    """Compact renderer for selected-dataset file queries."""

    output_contract = SelectedDatasetFileQueryResult
    unavailable_summary = "Selected dataset files: unavailable"

    @classmethod
    def render_payload(
        cls,
        payload: SelectedDatasetFileQueryResult,
        options: McpDevOutputRenderOptions,
    ) -> str:
        lines = [cls.selected_dataset_line(payload)]
        if payload.errors:
            return "\n".join(("Selected dataset files: failed", *lines))
        query = payload.query
        if query is None:
            lines.append("Query: <none>")
            return "\n".join(lines)
        lines.append(DatasetFileQueryRenderer.render_payload(query, options))
        row = cls.selected_row(payload)
        payload.target.for_is_selected_row_root_render_payload(row, query, lines)
        return "\n".join(lines)


class SelectedDatasetSampleRenderer(SelectedDatasetRenderer):
    """Compact renderer for selected-dataset image sampling."""

    output_contract = SelectedDatasetImageSampleResult
    unavailable_summary = "Selected dataset sample: <unavailable>"

    @classmethod
    def render_payload(
        cls,
        payload: SelectedDatasetImageSampleResult,
        options: McpDevOutputRenderOptions,
    ) -> str:
        lines = [
            cls.selected_dataset_line(payload),
            (
                f"Selected image: {cls.text(payload.image_path)} "
                f"auto={payload.auto_selected_image_path}"
            ),
        ]
        if payload.errors:
            return "\n".join(("Selected dataset sample: failed", *lines))
        lines.append(
            payload.render_sample_line(DatasetImageSampleRenderer, options)
        )
        return "\n".join(lines)


class SelectedDatasetStreamRenderer(SelectedDatasetRenderer):
    """Compact renderer for selected-dataset file streaming."""

    output_contract = SelectedDatasetFileStreamResult
    unavailable_summary = "Selected dataset stream: unavailable"

    @classmethod
    def render_payload(
        cls,
        payload: SelectedDatasetFileStreamResult,
        options: McpDevOutputRenderOptions,
    ) -> str:
        header = cls.selected_dataset_line(payload)
        if payload.errors:
            return "\n".join(("Selected dataset stream: failed", header))
        return "\n".join(
            (
                header,
                payload.render_stream_line(DatasetFileStreamRenderer, options),
            )
        )
